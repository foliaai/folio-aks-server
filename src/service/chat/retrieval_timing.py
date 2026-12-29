"""Compact retrieval timing payload shared by live frames and headless turns."""

from typing import Any, Dict, Optional


def build_retrieval_timing(
    params: Optional[Dict[str, Any]],
    recall_stats: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract small audit timing fields from retrieval params/stats.

    ``retrieval_params`` already carries pipeline wall time and phase timings;
    ``recall_stats.routes`` carries per-route wall/vectorization time. This helper
    deliberately drops query text, route plans and chunk identifiers so the payload
    stays compact enough for live frames and subagent steps.
    """
    timing: Dict[str, Any] = {}
    if isinstance(params, dict):
        if isinstance(params.get("execution_time_ms"), (int, float)):
            timing["execution_time_ms"] = params["execution_time_ms"]
        if isinstance(params.get("phase_timings"), dict):
            timing["phase_timings"] = params["phase_timings"]
    if isinstance(recall_stats, dict):
        embedding_stats = recall_stats.get("embedding_stats")
        if isinstance(embedding_stats, dict):
            compact_embedding_stats = {
                key: embedding_stats[key]
                for key in (
                    "model_requests",
                    "unique_texts",
                    "cache_hits",
                    "total_wait_ms",
                    "max_wait_ms",
                    "total_model_time_ms",
                    "max_model_time_ms",
                )
                if isinstance(embedding_stats.get(key), (int, float))
            }
            if compact_embedding_stats:
                timing["embedding_stats"] = compact_embedding_stats
        routes = []
        for route in recall_stats.get("routes") or []:
            if not isinstance(route, dict):
                continue
            item = {"route": route.get("route")}
            for key in ("execution_time_ms", "embedding_time_ms", "initialization_time_ms"):
                if isinstance(route.get(key), (int, float)):
                    item[key] = route[key]
            routes.append(item)
        if routes:
            timing["routes"] = routes
    return timing
