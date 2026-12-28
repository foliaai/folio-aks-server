"""Milvus manager factory thread-safety regression tests."""

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import src.db.milvus.connection.factory as factory


class MilvusFactoryThreadSafetyTest(unittest.TestCase):
    def test_concurrent_get_manager_creates_single_server_manager(self):
        """Concurrent first-use callers must share one Milvus manager instance."""

        class FakeMilvusManager:
            created_count = 0

            def __init__(self):
                # Keep the constructor window open so an unlocked factory reliably races.
                time.sleep(0.05)
                type(self).created_count += 1

        original_manager = factory._manager_instance
        factory._manager_instance = None
        try:
            with patch.object(factory, "MilvusManager", FakeMilvusManager):
                results = []
                errors = []

                def worker():
                    try:
                        results.append(factory.get_milvus_manager(mode="server"))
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
                self.assertEqual(FakeMilvusManager.created_count, 1)
        finally:
            factory._manager_instance = original_manager


if __name__ == "__main__":
    unittest.main()
