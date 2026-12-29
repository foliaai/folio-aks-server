"""LiteLLM initialization performance tests."""

import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import src.client.llm.client as llm_client_module


class LiteLLMInitializationTest(unittest.TestCase):
    def test_ac_perf_301_local_cost_map_is_default_before_litellm_import(self):
        """AC-PERF-301: cold import must not wait for the remote model cost map by default."""
        fake_litellm = types.SimpleNamespace()
        old_initialized = llm_client_module._LITELLM_INITIALIZED
        try:
            llm_client_module._LITELLM_INITIALIZED = False
            with patch.dict(sys.modules, {"litellm": fake_litellm}):
                with patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": ""}):
                    os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
                    llm_client_module._ensure_litellm_initialized()
                    self.assertEqual(
                        os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP"),
                        "true",
                    )
        finally:
            llm_client_module._LITELLM_INITIALIZED = old_initialized


if __name__ == "__main__":
    unittest.main()
