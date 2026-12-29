#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""历史消息 DTO 映射测试。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from api.routers.chat.sessions import _to_message_item


class SessionMessageMappingTest(unittest.TestCase):
    def test_metadata_citation_and_tool_timing_survive_history_mapping(self):
        citation = SimpleNamespace(
            chunk_id="catalog:file:file-1",
            document_id=None,
            knowledge_base_id="kb-1",
            score=1.0,
            chunk_type=None,
            page_index=None,
            section_title=None,
            file_id="file-1",
            file_name="demo.pdf",
            preview="文件元数据",
            source_type="file_metadata",
            alias="c1",
        )
        tool_call = SimpleNamespace(
            id="call-1",
            name="search_knowledge_base",
            arguments={"query_text": "demo"},
            result_brief=None,
            items_added=0,
            retrieval_chunks=None,
            retrieval_params=None,
            recall_stats=None,
            retrieval_timing={"execution_time_ms": 12.5},
            skipped=False,
            time_ms=None,
            execution_model=None,
        )
        message = SimpleNamespace(
            id="chatmsg_test",
            role="assistant",
            content="answer",
            thinking=None,
            thinking_ms=None,
            tool_calls=[tool_call],
            tool_call_id=None,
            citations=[citation],
            usage=None,
            finish_reason="stop",
            metadata={},
            create_time=None,
        )

        item = _to_message_item(message)

        self.assertEqual(item.citations[0].source_type, "file_metadata")
        self.assertEqual(
            item.tool_calls[0].retrieval_timing,
            {"execution_time_ms": 12.5},
        )
        self.assertFalse(item.tool_calls[0].skipped)


if __name__ == "__main__":
    unittest.main()
