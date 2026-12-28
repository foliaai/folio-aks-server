"""D1.1: time Model Lake directly, without the SDK or any tool execution.

uv run python -m scripts.benchmark_gateway_stream --env-file .env.jp \
    --output tmp_results/d11.jsonl --runs 4
"""

import argparse
import asyncio
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from loguru import logger

from scripts.benchmark_llm_latency import QUESTION, counting_text, measure, messages
from src.utils.env_manager import get_env_manager

GAP_MS = 50


async def events(response, row, elapsed):
    """Group Model Lake's single-line JSON events by arrival, not TCP read boundaries."""
    from src.client.llm.client import _yield_stream_chunks

    groups = row["groups"] = []
    row["done"] = False
    row["id_matches"] = None
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            row["done"] = True
            continue
        now = elapsed()
        data = json.loads(payload)
        if data.get("id"):
            row["id_matches"] = row["id_matches"] is not False and data["id"] == row["request_id"]
        if not groups or now - groups[-1]["last_ms"] >= GAP_MS:
            groups.append({"first_ms": now, "frames": 0, "text_chars": 0, "json_bytes": 0})
        group = groups[-1]
        group["last_ms"] = now
        group["frames"] += 1
        group["json_bytes"] += len(payload.encode())
        for chunk in _yield_stream_chunks(data):
            if not chunk.is_thought:
                group["text_chars"] += len(chunk.delta or "")
            yield chunk


async def probe(client, body, expected, row):
    start = time.perf_counter()

    def elapsed():
        return round((time.perf_counter() - start) * 1000, 2)

    async def trace(name, _info):
        key = name.split(".")[-2]
        if name.endswith(".complete") and key in {"connect_tcp", "start_tls", "send_request_body"}:
            row[key + "_ms"] = elapsed()

    async with client.stream("POST", "chat/completions", json=body, extensions={"trace": trace}) as response:
        row["headers_ms"] = elapsed()
        row["status"] = response.status_code
        row["request_id"] = response.headers.get("x-request-id")
        row["retry_after"] = "retry-after" in response.headers
        response.raise_for_status()
        row.update(await measure(events(response, row, elapsed), start=start, expected=expected))
        row["ok"] = row["done"] and (row["correct"] if expected else row["search_requested"])


async def run(args, out):
    logger.remove()
    env = get_env_manager(str(args.env_file))
    base, key = env.get_model_gateway_url(), env.get_model_gateway_key()
    if env.get_model_gateway_type() != "model_lake" or not base or not key:
        raise SystemExit("Requires the configured Model Lake profile")

    # Resolve profile-dependent imports only after loading the selected environment.
    from src.client.llm import resolve_preset_model
    from src.client.llm.thinking_adapter import get_thinking_adapter
    from src.prompts.chat.system_prompt import build_chat_system_prompt
    from src.service.chat.tool_policy import effective_agent_tools
    from src.service.chat.tools.registry import agent_tools_schema
    from src.utils.config_manager import get_config_manager

    cfg = get_config_manager().get_section("chat")
    model = resolve_preset_model(cfg["headless_model_preset"]).removeprefix("openai/")
    names = effective_agent_tools(query=QUESTION, enable_multimodal=False)
    tools = [s for s in agent_tools_schema() if s["function"]["name"] in names]
    system = build_chat_system_prompt(enabled_tools=names)
    cases = [(n, "off") for n in (4, 100, 200, 400, 800)] + [(100, "high"), (0, "high")]
    rng = random.Random(121)
    print(json.dumps({"model": model, "gap_ms": GAP_MS, "runs": args.runs}), file=out)
    headers = {"Authorization": f"Bearer {key}", "Accept-Encoding": "identity"}
    async with httpx.AsyncClient(base_url=base, headers=headers, timeout=60, trust_env=False) as client:
        for block in range(args.runs + 1):
            if block % 2:
                rng.shuffle(cases)
            order = cases if block % 2 else reversed(cases)
            for count, level in order if block else [(4, "off")]:
                case = f"output_{count}" if count else "dispatch"
                thinking = get_thinking_adapter(model).adapt(model=model, level_or_effort=level)
                body = {
                    "model": model, "messages": messages(case, system), "temperature": 0.3,
                    "max_tokens": 2048, "stream": True, "stream_options": {"include_usage": True},
                    **thinking.pop("extra_body", {}), **thinking,
                }
                if not count:
                    body.update(tools=tools, tool_choice="auto")
                row = {"block": block, "case": case, "level": level, "time": datetime.now(UTC).isoformat()}
                try:
                    async with asyncio.timeout(60):
                        await probe(client, body, counting_text(count), row)
                except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                    row.update(ok=False, error=type(exc).__name__)
                print(json.dumps(row), file=out, flush=True)
                print(block, case, level, row["ok"], row.get("headers_ms"), row.get("total_ms"),
                      [g["text_chars"] for g in row.get("groups", [])], flush=True)
                if not block and not row["ok"]:
                    raise SystemExit("Warmup failed; see metrics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=4)
    options = parser.parse_args()
    if not options.env_file.is_file() or options.runs < 1:
        parser.error("Provide an existing env file and a positive run count")
    with options.output.open("x", encoding="utf-8") as output:
        asyncio.run(run(options, output))
