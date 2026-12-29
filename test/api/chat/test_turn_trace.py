"""Trace id propagation hardening for headless turn API."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from api.routers.chat.turns import _resolve_trace_id


class TurnTraceTest(unittest.TestCase):
    def test_valid_caller_trace_id_is_preserved(self):
        self.assertEqual(_resolve_trace_id("call_00_ab-cd:ef.01"), "call_00_ab-cd:ef.01")

    def test_missing_or_unsafe_trace_id_is_replaced(self):
        for raw in (None, "", "bad\nheader", "中文", "x" * 129):
            with self.subTest(raw=raw):
                resolved = _resolve_trace_id(raw)
                self.assertTrue(resolved.startswith("aks-turn-"))
                self.assertNotEqual(resolved, raw)


if __name__ == "__main__":
    unittest.main()
