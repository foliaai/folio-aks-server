"""Demand-driven latency samples, not part of retrieval's critical path."""
import asyncio
import time
from contextlib import asynccontextmanager
from contextvars import Context
from uuid import uuid4

from pymilvus import utility

from src.db.milvus import get_milvus_manager
from src.db.mysql.connection.factory import get_mysql_manager
from src.db.redis.connection.factory import get_redis_manager
from src.utils.retrieval_trace import observe, stage


def _mysql():
    with get_mysql_manager().engine.connect() as conn:
        conn.exec_driver_sql("SELECT 1").scalar_one()


def _milvus():
    utility.get_server_version(using=get_milvus_manager().get_connection_alias(), timeout=2)


async def _redis():
    await (await get_redis_manager()).execute("PING")


def checks(mongo):
    return {
        "mysql": lambda: asyncio.to_thread(_mysql),
        "milvus": lambda: asyncio.to_thread(_milvus),
        "mongo": lambda: mongo.database.command("ping"),
        "redis": _redis,
    }


class DependencyProbe:
    def __init__(self):
        self.checks = None
        self.task = None
        self.sample_id = None
        self.next_at = 0

    @asynccontextmanager
    async def enabled(self, probes):
        self.checks = probes
        try:
            yield
        finally:
            self.checks = None
            if self.task:
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)
            self.task = self.sample_id = None
            self.next_at = 0

    def request(self):
        if not self.checks:
            return None
        now = time.monotonic()
        if now >= self.next_at and (not self.task or self.task.done()):
            self.next_at = now + 60
            self.sample_id = uuid4().hex[:16]
            self.task = asyncio.create_task(self._sample(), context=Context())
        return self.sample_id

    async def _sample(self):
        async def run(name, probe):
            with stage(name):
                async with asyncio.timeout(3):
                    await probe()

        with observe("dependencies") as event:
            event["sample"] = self.sample_id
            results = await asyncio.gather(*(run(k, v) for k, v in self.checks.items()), return_exceptions=True)
            if any(isinstance(r, BaseException) for r in results):
                event["status"] = "partial"


dependency_probe = DependencyProbe()
