"""Offline checks for the Model Lake delivery probe."""

import unittest

import httpx

from scripts.benchmark_gateway_stream import events
from scripts.benchmark_llm_latency import measure


class GatewayStreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_delivery_groups(self):
        """AC-D11-01: HTTP reads, SSE events and arrival groups are different."""
        async def payload():
            yield b': ping\n\ndata: {"id":"r","choi'
            yield (b'ces":[{"delta":{"reasoning_content":"private"}}]}\n\n'
                   b'data: {"id":"r","choices":[{"delta":{"content":"3"}}]}\n\n')
            yield (b'data: {"id":"r","choices":[{"delta":{"content":"2"}}]}\n\n'
                   b'data: {"id":"r","choices":[{"finish_reason":"stop"}]}\n\n'
                   b'data: [DONE]\n\n')

        row = {"request_id": "r"}
        response = httpx.Response(200, content=payload())
        result = await measure(events(response, row, iter([15, 16, 800, 802]).__next__))
        self.assertTrue(result["correct"])
        self.assertTrue(row["done"])
        self.assertTrue(row["id_matches"])
        self.assertEqual([group["frames"] for group in row["groups"]], [2, 2])
        self.assertEqual([group["text_chars"] for group in row["groups"]], [1, 1])
        self.assertNotIn("private", repr(row))

    async def test_incomplete_stream(self):
        """AC-D11-02: a payload without DONE must not count as complete."""
        response = httpx.Response(200, content=b'data: {"id":"other","choices":[]}\n\n')
        row = {"request_id": "r"}
        await measure(events(response, row, lambda: 10))
        self.assertFalse(row["done"])
        self.assertFalse(row["id_matches"])
