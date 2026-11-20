"""Validate interruption receipts with real Pydantic AI message contracts."""
import unittest

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelRequest, ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart

from pm_coder import interrupted_tool_calls


class InterruptedToolTests(unittest.TestCase):
    def test_completed_results_remain_unchanged(self) -> None:
        returned = ToolReturnPart(tool_name="read", tool_call_id="done", content="actual stored result")
        history: list[ModelMessage] = [
            ModelResponse(parts=[ToolCallPart(tool_name="read", tool_call_id="done", args={})]),
            ModelRequest(parts=[returned])]
        repaired = interrupted_tool_calls(history)
        self.assertIs(repaired, history)
        self.assertIs(repaired[-1].parts[0], returned)

    def test_unknown_outcome_keeps_call_identity_and_reconciliation_requirement(self) -> None:
        call = ToolCallPart(tool_name="external_write", tool_call_id="uncertain-write", args={"value": 1})
        history: list[ModelMessage] = [ModelResponse(parts=[call])]
        repaired = interrupted_tool_calls(history)
        self.assertIs(repaired[0].parts[0], call)
        returned = repaired[-1].parts[0]
        self.assertIsInstance(returned, ToolReturnPart)
        if not isinstance(returned, ToolReturnPart):
            self.fail("Missing interrupted tool receipt")
        self.assertEqual(returned.tool_call_id, "uncertain-write")
        self.assertEqual(returned.outcome, "interrupted")
        self.assertIn("outcome is unknown", str(returned.content))
        self.assertIn("inspect actual state", str(returned.content))
        round_trip = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(repaired))
        self.assertEqual(round_trip[-1].parts[0], returned)

    def test_existing_tool_retry_is_already_an_answer(self) -> None:
        history: list[ModelMessage] = [
            ModelResponse(parts=[ToolCallPart(tool_name="read", tool_call_id="retry", args={})]),
            ModelRequest(parts=[RetryPromptPart(tool_name="read", tool_call_id="retry", content="Retry this read")])]
        self.assertIs(interrupted_tool_calls(history), history)
