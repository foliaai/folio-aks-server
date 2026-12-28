"""检索服务内共享 Milvus 仓储，不跨服务生命周期或写入任务缓存。"""

import asyncio
import threading
from typing import TypeVar, cast

from loguru import logger

from src.db.milvus.repositories import (
    AtomicQARepository,
    BaseRepository,
    ChunkRepository,
    EnhancedChunkRepository,
    FileSummaryRepository,
    SectionRepository,
    SectionSummaryRepository,
    SPORepository,
    TagRepository,
)

_Repo = TypeVar("_Repo", bound=BaseRepository)


class MilvusRepositories:
    """相同集合只初始化一次；不同集合可并发初始化，失败时不缓存。"""

    def __init__(self) -> None:
        self._instances: dict[type[BaseRepository], BaseRepository] = {}
        self._locks = {cls: threading.Lock() for cls in (
            ChunkRepository, SectionRepository, EnhancedChunkRepository,
            FileSummaryRepository, SectionSummaryRepository, AtomicQARepository,
            SPORepository, TagRepository,
        )}

    def get(self, cls: type[_Repo]) -> _Repo:
        with self._locks[cls]:
            if cls not in self._instances:
                self._instances[cls] = cls()
            return cast(_Repo, self._instances[cls])

    async def prewarm(self) -> None:
        """保留启动时的全部集合检查，包括非默认路由使用的集合。"""
        slots = asyncio.Semaphore(4)

        async def initialize(cls: type[BaseRepository]) -> bool:
            try:
                async with slots:
                    await asyncio.to_thread(self.get, cls)
                return True
            except Exception as exc:
                logger.warning(f"Milvus 集合初始化失败 {cls.__name__}: {exc}")
                return False

        ready = await asyncio.gather(*(initialize(cls) for cls in self._locks))
        logger.info(f"Milvus 集合初始化成功 {sum(ready)}/{len(ready)}")
