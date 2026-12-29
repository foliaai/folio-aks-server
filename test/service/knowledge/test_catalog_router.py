"""P0 lightweight catalog routing tests."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.service.knowledge.catalog_router import detect_catalog_intent


class CatalogRouterTest(unittest.TestCase):
    def assertAction(self, query, action, keyword=None, file_type=None):
        intent = detect_catalog_intent(query)
        self.assertIsNotNone(intent, query)
        self.assertEqual(intent.action, action)
        self.assertEqual(intent.keyword, keyword)
        self.assertEqual(intent.file_type, file_type)

    def test_positive_catalog_queries(self):
        """AC-ROUTE-001: pure list/count/file-existence questions take the metadata path."""
        self.assertAction(
            "[@测试知识库](kb://kb-82772a3d-2b3f-4155-8fc1-6e6fa8601726) 有什么文档？",
            "list",
        )
        self.assertAction("这个知识库里有哪些文件？", "list")
        self.assertAction("列出所有 PDF", "list", file_type=".pdf")
        self.assertAction("有多少个文档？", "overview")
        self.assertAction("这个库里有几份 pdf 文件", "overview", file_type=".pdf")
        self.assertAction("有没有 0805Y1_1162650.pdf？", "lookup", keyword="0805Y1_1162650.pdf")
        self.assertAction('@{"知识库":"测试知识库"} 有什么文档？', "list")

    def test_content_questions_never_take_catalog_path(self):
        """AC-ROUTE-002: content-bearing questions stay on the evidence-retrieval path."""
        negatives = [
            "哪些文档支持 5V 供电？",
            "有哪些文档包含故障率数据？",
            "列出 PDF 并告诉我各自的额定电压",
            "有没有 AC 100.pdf 中的测试结果？",
            "列出第0页文件",
            "列出 PDF 和 Word 文件",
            "PDF 第二页",
            "这份文档讲了什么？",
            "有哪些文档提到 FLEXITERM？",
            "总结一下知识库内容",
            "0805Y1_1162650.pdf 的容值范围是多少？",
            "文档里 HOW TO ORDER 图片写了什么？",
            "列出关于电容弯曲测试的文档",
            "文件内容包含哪些型号？",
            "帮我对比这些 PDF 的参数",
        ]
        for query in negatives:
            with self.subTest(query=query):
                self.assertIsNone(detect_catalog_intent(query))

    def test_exact_metadata_filters(self):
        """AC-A1/A3: consume the whole request and preserve filename spaces."""
        self.assertAction("有没有 AC 100.pdf？", "lookup", keyword="AC 100.pdf")
        self.assertAction("有哪些文件夹？", "folders")
        self.assertAction("有多少个文件夹？", "folder_count")
        self.assertEqual(detect_catalog_intent("只列出处理失败的文件").status, "failed")
        self.assertEqual(detect_catalog_intent("列出第二页文件").page, 2)
        self.assertEqual(detect_catalog_intent("列出 PDF 第 12 页").page, 12)

    def test_long_or_ambiguous_queries_do_not_route(self):
        """AC-ROUTE-003: routing is conservative for compound or ambiguous asks."""
        for query in (
            "有什么文档？然后总结第一份",
            "有哪些文件，顺便解释规格参数",
            "如果没有文档就告诉我为什么检索不到内容",
        ):
            with self.subTest(query=query):
                self.assertIsNone(detect_catalog_intent(query))


if __name__ == "__main__":
    unittest.main()
