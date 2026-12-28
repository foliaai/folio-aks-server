"""Internal retrieval telemetry. Never serialize requests, responses or exception text."""
import asyncio
import hashlib
import json
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

from loguru import logger


_trace: ContextVar[dict | None] = ContextVar("retrieval_trace", default=None)
_route: ContextVar[dict | None] = ContextVar("retrieval_route", default=None)


def _ms(start):
    return round((perf_counter() - start) * 1000, 3)


@contextmanager
def observe(operation: str, turn=None, call=None):
    event = {"operation": operation, "status": "ok", "routes": []}
    for name, value in (("turn", turn), ("call", call)):
        if isinstance(value, str) and value:
            event[name] = hashlib.sha256(value.encode(errors="replace")).hexdigest()[:16]
    token = _trace.set(event)
    start = perf_counter()
    try:
        yield event
    except asyncio.CancelledError:
        event["status"] = "cancelled"
        raise
    except Exception:
        event["status"] = "error"
        raise
    finally:
        _trace.reset(token)
        event["wall_ms"] = _ms(start)
        try:
            logger.info("retrieval_trace {}", json.dumps(event, separators=(",", ":")))
        except Exception:
            # Diagnostics must not replace a successful result or the original exception.
            pass


@contextmanager
def stage(name: str):
    row = _route.get() or _trace.get()
    if row is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    except BaseException:
        row[name + "_failed"] = True
        raise
    finally:
        row[name + "_ms"] = _ms(start)


@contextmanager
def route_span(name: str, top_k: int, init_ms: float):
    # Each gather task gets its own row, even for multiple rewrites of one route.
    row = {"route": name, "top_k": top_k, "init_ms": round(init_ms, 3)}
    event = _trace.get()
    if event is not None:
        event["routes"].append(row)
    token = _route.set(row)
    try:
        with stage("execute"):
            yield row
    finally:
        _route.reset(token)


def record_init_failure(name: str, init_ms: float):
    event = _trace.get()
    if event is not None:
        event["routes"].append({"route": name, "init_ms": round(init_ms, 3), "init_failed": True})


async def run_search(search, **kwargs):
    """Separate queueing from work inside the executor; to_thread propagates the route."""
    submitted = perf_counter()

    def worker():
        row = _route.get()
        if row is not None:
            row["worker_wait_ms"] = _ms(submitted)
        with stage("repository"):
            return search(**kwargs)

    return await asyncio.to_thread(worker)


def timed_call(name, fn, *args, **kwargs):
    with stage(name):
        return fn(*args, **kwargs)


def _numbers(source, keys):
    return {key: round(value, 3) for key in keys
            if isinstance(value := getattr(source, key, None), (int, float))}


def trace_pipeline(fn):
    """Reuse existing phase timings. Shared embedding waits overlap and are not additive."""
    @wraps(fn)
    async def wrapped(*args, **kwargs):
        event = _trace.get()
        context = observe("pipeline") if event is None else nullcontext(event)
        with context as record:
            with stage("pipeline"):
                response = await fn(*args, **kwargs)
            record["phases"] = _numbers(response.phase_timings, (
                "planning_ms", "recall_ms", "alignment_ms", "fusion_ms", "rerank_ms",
            ))
            stats = response.recall_stats
            if stats and stats.embedding_stats:
                record["embedding"] = _numbers(stats.embedding_stats, (
                    "model_requests", "cache_hits", "unique_texts", "max_wait_ms",
                    "total_model_time_ms", "max_model_time_ms",
                ))
            return response

    return wrapped
