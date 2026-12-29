"""RouteRegistry concurrent first-use regression tests."""

import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.retrieve.capabilities.base import BaseCapability, CapabilityDescriptor
from src.retrieve.pipeline.route_registry import RouteRegistry
from src.retrieve.types.result import RetrieveResult


class _SlowCapability(BaseCapability):
    created_count = 0

    def __init__(self):
        super().__init__()
        time.sleep(0.05)
        type(self).created_count += 1

    async def _do_execute(self, **kwargs):
        return RetrieveResult(items=[], total_count=0)

    def describe(self):
        return CapabilityDescriptor(
            name="slow",
            display_name="slow",
            description="slow",
            input_schema={},
            output_type="RetrieveResult",
        )


class RouteRegistryThreadSafetyTest(unittest.TestCase):
    def test_concurrent_first_get_creates_single_capability_instance(self):
        registry = RouteRegistry()
        registry._initialized = True
        registry._definitions["slow"] = _SlowCapability
        _SlowCapability.created_count = 0

        results = []
        errors = []

        def worker():
            try:
                results.append(registry.get("slow"))
            except Exception as exc:  # pragma: no cover - diagnostic path
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 4)
        self.assertEqual(len({id(item) for item in results}), 1)
        self.assertEqual(_SlowCapability.created_count, 1)


if __name__ == "__main__":
    unittest.main()
