"""Deterministic ADK model for tests and offline use.

Selected automatically when GENAI_BACKEND=fake (mirroring the shared
model convention), or injectable per-call. It plays a scripted,
deterministic investigation: inspects the conversation for which tools
already produced responses, calls the next one in canonical order, then
invokes the human-review gate and finishes with a short text reply.

No network, no randomness -- test runs are reproducible.
"""

from typing import AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

EVIDENCE_TOOL_ORDER = [
    "get_transaction_evidence",
    "get_device_evidence",
    "get_customer_history",
    "get_bank_policy",
]
DUP_TOOL = "find_duplicate_transactions"
GATE_TOOL = "request_human_review"


class InvestigationFakeLlm(BaseLlm):
    model: str = "fake-adk-llm"

    def __init__(
        self,
        *,
        duplicate: bool = False,
        available: bool = True,
        skip_tools: tuple[str, ...] = (),
    ) -> None:
        super().__init__(model="fake-adk-llm")
        self._duplicate = duplicate
        self._available = available
        self._skip = set(skip_tools)

    def _order(self) -> list[str]:
        order = [t for t in EVIDENCE_TOOL_ORDER if t not in self._skip]
        if self._duplicate and DUP_TOOL not in self._skip:
            order.append(DUP_TOOL)
        order.append(GATE_TOOL)
        return order

    @staticmethod
    def _answered_tools(llm_request) -> set[str]:
        answered: set[str] = set()
        for content in llm_request.contents:
            for part in content.parts or []:
                if part.function_response and part.function_response.name:
                    answered.add(part.function_response.name)
        return answered

    async def generate_content_async(
        self, llm_request, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        if not self._available:
            raise RuntimeError("fake adk model configured unavailable")
        answered = self._answered_tools(llm_request)
        for name in self._order():
            if name not in answered:
                part = types.Part.from_function_call(name=name, args={})
                break
        else:
            part = types.Part(
                text="Evidence gathered; awaiting analyst review decision."
            )
        yield LlmResponse(
            content=types.Content(role="model", parts=[part])
        )
