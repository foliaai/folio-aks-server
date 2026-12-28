"""MySQL manager factory thread-safety regression tests."""

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.db.mysql.connection.factory import MySQLManagerFactory


class MySQLFactoryThreadSafetyTest(unittest.TestCase):
    def test_concurrent_get_manager_creates_single_mysql_manager(self):
        """Concurrent first-use callers must share one MySQL manager instance."""

        class FakeMySQLServerManager:
            created_count = 0

            def __init__(self, **kwargs):
                # Keep the constructor window open so an unlocked factory reliably races.
                time.sleep(0.05)
                type(self).created_count += 1

        original_managers = dict(MySQLManagerFactory._managers)
        MySQLManagerFactory._managers.clear()
        try:
            with patch(
                "src.db.mysql.connection.factory.MySQLServerManager",
                FakeMySQLServerManager,
            ):
                results = []
                errors = []

                def worker():
                    try:
                        results.append(MySQLManagerFactory.get_manager("mysql"))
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
                self.assertEqual(FakeMySQLServerManager.created_count, 1)
        finally:
            MySQLManagerFactory._managers.clear()
            MySQLManagerFactory._managers.update(original_managers)


if __name__ == "__main__":
    unittest.main()
