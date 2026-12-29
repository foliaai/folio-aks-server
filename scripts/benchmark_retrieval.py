#!/usr/bin/env python3
"""Measure the deterministic content-retrieval pipeline against a real environment.

Example:
    uv run python scripts/benchmark_retrieval.py \
      --env-file .env.jp \
      --kb-id kb-f6969c58-b299-48a5-bfd3-be6bfc06521e \
      --query 'FastSegFormer 的主要内容是什么？' \
      --warmup 1 --runs 8

The script prints JSON only on stdout (apart from library warnings) so results can
be copied into验收记录. It never prints credentials or chunk text.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _nearest_rank(values: List[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * percentile))
    return ordered[index]


def _summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = [
        "wall_ms",
        "execution_ms",
        "recall_ms",
        "alignment_ms",
        "fusion_ms",
        "rerank_ms",
    ]
    result: Dict[str, Any] = {}
    for key in keys:
        values = [float(row[key]) for row in rows]
        result[key] = {
            "mean": round(statistics.mean(values), 2),
            "p50": round(statistics.median(values), 2),
            "p95_nearest": round(_nearest_rank(values, 0.95), 2),
            "min": round(min(values), 2),
            "max": round(max(values), 2),
        }
    result["embedding_calls_per_run"] = sorted({
        (row["dense_embedding_calls"], row["sparse_embedding_calls"]) for row in rows
    })
    result["items_per_run"] = sorted({int(row["items"]) for row in rows})
    return result


async def _run(args: argparse.Namespace) -> Dict[str, Any]:
    from src.utils.env_manager import get_env_manager

    # Create the singleton before overriding the environment, otherwise its first
    # lazy construction would reload the default .env and overwrite --env-file.
    get_env_manager()

    if args.env_file:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / args.env_file, override=True)

    if not args.verbose:
        from loguru import logger

        logger.remove()

    from src.client.embedding import EmbeddingClient, SparseEmbeddingClient
    from src.db.mongodb.mongodb_manager import MongoDBManager
    from src.retrieve.pipeline.types import RetrieveRequest
    from src.retrieve.types.query import MetadataFilter
    from src.service.knowledge.retrieve_service import RetrieveService

    await MongoDBManager.get_instance()
    service = RetrieveService()
    request = RetrieveRequest(
        query_text=args.query,
        filters=MetadataFilter(knowledge_base_id=args.kb_id),
        top_k=args.top_k,
    )

    for _ in range(args.warmup):
        await service.retrieve(request)

    original_dense = EmbeddingClient.aembed
    original_sparse = SparseEmbeddingClient.aembed_sparse
    counts = {"dense": 0, "sparse": 0}

    async def count_dense(self, text):
        counts["dense"] += 1
        return await original_dense(self, text)

    async def count_sparse(self, text):
        counts["sparse"] += 1
        return await original_sparse(self, text)

    EmbeddingClient.aembed = count_dense
    SparseEmbeddingClient.aembed_sparse = count_sparse

    rows: List[Dict[str, Any]] = []
    try:
        for index in range(args.runs):
            before = dict(counts)
            started = time.perf_counter()
            response = await service.retrieve(request)
            wall_ms = (time.perf_counter() - started) * 1000
            routes = []
            embedding_stats = None
            if response.recall_stats is not None:
                routes = [
                    {
                        "route": route.route,
                        "execution_time_ms": round(route.execution_time_ms, 2),
                        "embedding_time_ms": round(route.embedding_time_ms, 2),
                        "initialization_time_ms": round(route.initialization_time_ms, 2),
                        "recalled_count": route.recalled_count,
                    }
                    for route in response.recall_stats.routes
                ]
                if response.recall_stats.embedding_stats is not None:
                    embedding_stats = response.recall_stats.embedding_stats.model_dump()
            rows.append({
                "run": index + 1,
                "wall_ms": round(wall_ms, 2),
                "execution_ms": round(response.execution_time_ms, 2),
                "recall_ms": round(response.phase_timings.recall_ms, 2),
                "alignment_ms": round(response.phase_timings.alignment_ms, 2),
                "fusion_ms": round(response.phase_timings.fusion_ms, 2),
                "rerank_ms": round(response.phase_timings.rerank_ms, 2),
                "dense_embedding_calls": counts["dense"] - before["dense"],
                "sparse_embedding_calls": counts["sparse"] - before["sparse"],
                "items": len(response.items),
                "routes": routes,
                "embedding_stats": embedding_stats,
            })
    finally:
        EmbeddingClient.aembed = original_dense
        SparseEmbeddingClient.aembed_sparse = original_sparse

    return {
        "config": {
            "kb_id": args.kb_id,
            "top_k": args.top_k,
            "warmup": args.warmup,
            "runs": args.runs,
            "env_file": args.env_file,
        },
        "rows": rows,
        "summary": _summary(rows) if rows else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AKS content retrieval pipeline")
    parser.add_argument("--env-file", default=".env", help="env file relative to repo root")
    parser.add_argument("--kb-id", required=True, help="knowledge base id used as MetadataFilter")
    parser.add_argument("--query", required=True, help="content query text")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--verbose", action="store_true", help="keep loguru output")
    args = parser.parse_args()

    result = asyncio.run(_run(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
