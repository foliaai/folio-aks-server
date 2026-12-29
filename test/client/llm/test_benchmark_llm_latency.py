"""Offline tests for the D1 streaming benchmark."""

import unittest

import httpx

from scripts.benchmark_llm_latency import measure, observe_http
from src.client.llm.types import StreamChunk, TokenUsage, ToolCallDelta


class LatencyTest(unittest.IsolatedAsyncioTestCase):
    async def test_transport_measurement(self):
        """AC-D1-04: don't buffer the stream or export headers/body during observation."""
        async def body():
            yield b"first"
            self.assertIn("http_first_ms", timings)
            yield b"second"

        def handle(request):
            return httpx.Response(200, content=body(), headers={"x-example": "private"})

        timings = {}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            with observe_http(timings):
                async with client.stream("POST", "https://test/v1/chat/completions") as response:
                    self.assertEqual([chunk async for chunk in response.aiter_bytes()], [b"first", b"second"])
        self.assertEqual(timings["http_chunks"], 2)
        self.assertLessEqual(timings["headers_ms"], timings["http_first_ms"])
        self.assertNotIn("private", repr(timings))

    async def test_separate_thinking_and_text(self):
        """AC-D1-01: usage is not output; thinking is not visible text."""
        async def stream():
            yield StreamChunk(delta="", usage=TokenUsage(prompt_tokens=124))
            yield StreamChunk(delta="not published", is_thought=True)
            yield StreamChunk(delta=" ")
            yield StreamChunk(delta="32")
            yield StreamChunk(delta="", finish_reason="stop")

        result = await measure(stream(), clock=iter(range(10)).__next__)
        self.assertEqual(result["first_event_ms"], 1000)
        self.assertEqual(result["first_text_ms"], 3000)
        self.assertEqual(result["first_kind"], "thinking.delta")
        self.assertEqual(result["prompt_tokens"], 124)
        self.assertTrue(result["correct"])
        self.assertNotIn("not published", repr(result))

    async def test_tool_only(self):
        """AC-D1-02: model tool selection must not masquerade as a text answer."""
        async def stream():
            yield StreamChunk(delta="", tool_call_delta=ToolCallDelta(
                index=0, name="search_knowledge_base", id="call",
                arguments_delta='{"query_text":"private"}',
            ))
            yield StreamChunk(delta="", finish_reason="tool_calls")

        result = await measure(stream())
        self.assertIsNone(result["first_text_ms"])
        self.assertEqual(result["first_event_ms"], result["first_tool_ms"])
        self.assertTrue(result["search_requested"])
        self.assertFalse(result["correct"])
        self.assertNotIn("private", repr(result))

    async def test_truncated_answer(self):
        """AC-D1-03: reject truncation even when the partial answer looks right."""
        async def stream():
            yield StreamChunk(delta="32")
            yield StreamChunk(delta="", finish_reason="length")

        self.assertFalse((await measure(stream()))["correct"])
