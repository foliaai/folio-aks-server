"""D1: single-flight AKS model probes with synthetic data, no tool execution.

uv run python scripts/benchmark_llm_latency.py --env-file .env.jp --runs 4 \
    --output tmp_results/d1.jsonl
Each block is shuffled, then repeated in reverse order in the next block.
"""

import argparse
import asyncio
import json
import random
import sys
import time
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from loguru import logger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.env_manager import get_env_manager

QUESTION = "FastSegFormer 的训练参数是什么？"
SIZES = {"short": 0, "medium": 120, "long": 420}


@contextmanager
def observe_http(row):
    """Observe the existing SDK's streamed HTTPX response only in the serial CLI."""
    send = httpx.AsyncClient.send
    start = time.perf_counter()

    def elapsed():
        return round((time.perf_counter() - start) * 1000, 2)

    async def timed_send(client, request, **kwargs):
        response = await send(client, request, **kwargs)
        if request.url.path.endswith("/chat/completions") and kwargs.get("stream"):
            row["headers_ms"] = elapsed()
            row["compressed"] = response.headers.get("content-encoding", "identity") != "identity"
            raw = response.aiter_raw

            async def timed_raw(*args, **kw):
                async for part in raw(*args, **kw):
                    row["http_last_ms"] = elapsed()
                    row.setdefault("http_first_ms", row["http_last_ms"])
                    row["http_chunks"] = row.get("http_chunks", 0) + 1
                    yield part

            response.aiter_raw = timed_raw
        return response

    with patch.object(httpx.AsyncClient, "send", timed_send):
        yield start


async def measure(stream, clock=time.perf_counter, *, start=None, expected="32"):
    from src.chat.stream_buffer import StreamAccumulator, StreamEventType

    acc = StreamAccumulator()
    first = kind = text = tool = None
    if start is None:
        start = clock()
    async for chunk in stream:
        for event in acc.feed(chunk):
            ms = round((clock() - start) * 1000, 2)
            if first is None:
                first, kind = ms, event.type.value
            if event.type == StreamEventType.CONTENT_DELTA and event.text.strip() and text is None:
                text = ms
            if event.type == StreamEventType.TOOL_CALL_STARTED and tool is None:
                tool = ms
    total = round((clock() - start) * 1000, 2)
    response = acc.finalize()
    return {
        "first_event_ms": first, "first_kind": kind, "first_text_ms": text,
        "first_tool_ms": tool, "total_ms": total, "finish": acc.finish_reason,
        "thinking_seen": bool(response.thinking),
        "requested_tools": [call.name for call in response.tool_calls],
        "correct": acc.finish_reason == "stop" and not response.tool_calls and response.content.strip() == expected,
        "search_requested": acc.finish_reason == "tool_calls" and any(
            call.name == "search_knowledge_base" and str(call.arguments.get("query_text") or "").strip()
            for call in response.tool_calls
        ),
        **response.usage.model_dump(),
    }


def counting_text(count):
    return ",".join(f"{i:03}" for i in range(1, count + 1))


def messages(case, system):
    if case.startswith("output_"):
        count = int(case.split("_")[1])
        return [{"role": "user", "content": (
            f"从001开始连续列出{count}个三位十进制数，用英文逗号分隔。只输出数字和逗号，不要空格或解释。"
        )}]
    if case == "dispatch":
        return [{"role": "system", "content": system}, {"role": "user", "content": QUESTION}]

    # Change the prefix to avoid measuring repeated identical prompts as a length effect.
    prefix = f"模拟数据集 {uuid4().hex[:12]}\n"
    rows = "".join(
        f"实验 {i:04d}：对照组批次大小 {8 + i % 16}，训练 {50 + i % 40} 轮，使用随机裁剪。\n"
        for i in range(SIZES[case])
    )
    return [{"role": "user", "content": (
        prefix + rows + "目标组：FastSegFormer，训练 100 轮，批次大小 32。\n"
        "只根据以上模拟记录回答，资料已足够，不要调用工具。"
        "目标组的训练批次大小是多少？只输出一个整数。"
    )}]


async def run(args, out):
    logger.remove()
    get_env_manager(str(args.env_file))
    # Resolve the JP profile before importing modules which cache model settings.
    from src.client.llm import create_llm_client_from_model, resolve_preset_model
    from src.client.llm.registry import get_litellm_registry
    from src.prompts.chat.system_prompt import build_chat_system_prompt
    from src.service.chat.tool_policy import effective_agent_tools
    from src.service.chat.tools.registry import agent_tools_schema
    from src.utils.config_manager import get_config_manager

    cfg = get_config_manager().get_section("chat")
    model = resolve_preset_model(cfg["headless_model_preset"])
    registry = get_litellm_registry()
    info = next((item for item in registry.list_models() if item.id == model), None)
    levels = ("off", "low", "high")
    if not info or not set(levels).issubset(info.thinking_levels or []):
        raise SystemExit("Headless profile missing or does not support off/low/high")
    client = create_llm_client_from_model(model=model, chat_template_preset=cfg["user_chat_template_preset"])
    efforts = {level: registry.resolve_reasoning_effort(model, level) for level in levels}
    names = effective_agent_tools(query=QUESTION, enable_multimodal=False)
    tools = [schema for schema in agent_tools_schema() if schema["function"]["name"] in names]
    system = build_chat_system_prompt(enabled_tools=names)
    cases = [(size, enabled, level) for size in SIZES for enabled in (False, True) for level in levels]
    cases += [("dispatch", True, level) for level in levels]
    if args.probe_stream:
        cases = [(size, size == "dispatch", level)
                 for size in ("output_4", "output_100", "dispatch") for level in ("off", "high")]
    rng = random.Random(args.seed)
    meta = {
        "model": model, "default_level": info.default_thinking_level, "efforts": efforts,
        "tools": names, "temperature": client.config.temperature, "seed": args.seed,
        "runs": args.runs, "rows": SIZES, "max_tokens": 1024, "retries": 0,
        "probe_stream": args.probe_stream,
    }
    print(json.dumps(meta), file=out, flush=True)
    print(meta, flush=True)
    for block in range(args.runs + 1):
        if block == 0:
            order = [("short", False, "off")]
        elif block % 2:
            rng.shuffle(cases)
            order = cases
        else:
            order = reversed(cases)
        for size, enabled, level in order:
            row = {
                "time": datetime.now(UTC).isoformat(), "block": block, "case": size,
                "tools": enabled, "level": level,
            }
            try:
                expected = counting_text(int(size.split("_")[1])) if size.startswith("output_") else "32"
                stream = client.astream(
                    messages(size, system), tools=tools if enabled else None,
                    tool_choice="auto" if enabled else None, reasoning_effort=efforts[level],
                    max_tokens=meta["max_tokens"], num_retries=0,
                )
                async with asyncio.timeout(60):
                    with observe_http(row) if args.probe_stream else nullcontext() as start:
                        row.update(await measure(stream, start=start, expected=expected))
            except Exception as exc:  # noqa: BLE001 - retain failed samples without provider payloads
                row["error"] = type(exc).__name__
            print(json.dumps(row), file=out, flush=True)
            print(block, size, enabled, level, row.get("error") or row["first_kind"],
                  row.get("first_event_ms"), row.get("first_text_ms"), row.get("total_ms"),
                  row.get("prompt_tokens"), row.get("cached_tokens"),
                  row.get("search_requested" if size == "dispatch" else "correct"), flush=True)
            if block == 0 and not row.get("correct"):
                raise SystemExit("Warmup failed; see metrics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=121)
    parser.add_argument("--probe-stream", action="store_true", help="Compare short/long output and HTTP arrival")
    options = parser.parse_args()
    if not options.env_file.is_file() or options.runs < 1:
        parser.error("Provide an existing env file and a positive run count")
    with options.output.open("x", encoding="utf-8") as output:
        asyncio.run(run(options, output))
