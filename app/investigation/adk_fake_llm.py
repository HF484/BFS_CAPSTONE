"""Deterministic ADK models for tests and offline use.

Selected automatically when GENAI_BACKEND=fake (mirroring the shared
model convention), or injectable per-call. One instance serves the whole
agent tree: it inspects ``llm_request.tools_dict`` to learn which agent
it is playing.

- Coordinator (has ``transfer_to_agent``): transfers to the six
  specialists in the fixed rubric order, then closes with a short text.
- Specialist: calls each of its declared tools once (canonical order),
  then replies with a short summary. The human-review specialist calls
  the gated ``request_human_review`` tool, which pauses the run.

No network, no randomness -- test runs are reproducible.
"""

from typing import AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

TRANSFER_TOOL = "transfer_to_agent"
GATE_TOOL = "request_human_review"
COORDINATOR_NAME = "investigation_coordinator"

# Rubric-mandated specialist order. Names match the agent tree in
# adk_runtime.py.
SPECIALIST_ORDER = [
    "complaint_intake",
    "transaction_device_evidence",
    "risk_indicator_customer_history",
    "banking_policy_retrieval",
    "reporting_recommendation",
    "human_review_compliance",
]

EVIDENCE_TOOL_ORDER = [
    "get_transaction_evidence",
    "get_device_evidence",
    "get_customer_history",
    "get_bank_policy",
]
DUP_TOOL = "find_duplicate_transactions"
INTAKE_TOOL = "get_intake_result"
SUMMARY_TOOL = "get_evidence_summary"

# Canonical call order inside a specialist: evidence sources, then the
# auxiliary lookups, then the review gate last.
_SPECIALIST_TOOL_ORDER = (
    EVIDENCE_TOOL_ORDER
    + [DUP_TOOL, INTAKE_TOOL, SUMMARY_TOOL, GATE_TOOL]
)


def _iter_parts(llm_request):
    for content in llm_request.contents:
        for part in content.parts or []:
            yield part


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

    # -- scripted behaviour -------------------------------------------

    def _order(self) -> list[str]:
        """Backward-compatible hook: subclasses (e.g. _NoGateLlm) trim
        the canonical tool order. The specialist filters it to the tools
        the agent actually declares."""
        order = [t for t in _SPECIALIST_TOOL_ORDER if t not in self._skip]
        return order

    @staticmethod
    def _answered_tools(llm_request) -> set[str]:
        answered: set[str] = set()
        for part in _iter_parts(llm_request):
            if part.function_response and part.function_response.name:
                answered.add(part.function_response.name)
        return answered

    @staticmethod
    def _transferred_agents(llm_request) -> list[str]:
        """Specialists the coordinator already handed off to, in order."""
        done: list[str] = []
        for part in _iter_parts(llm_request):
            fc = part.function_call
            if fc and fc.name == TRANSFER_TOOL:
                name = (fc.args or {}).get("agent_name")
                if name and name not in done:
                    done.append(name)
        return done

    def _coordinator_part(self, llm_request) -> types.Part:
        done = self._transferred_agents(llm_request)
        for name in SPECIALIST_ORDER:
            if name not in done:
                return types.Part.from_function_call(
                    name=TRANSFER_TOOL, args={"agent_name": name}
                )
        return types.Part(
            text="All specialists reported; the investigation awaits "
                 "analyst review."
        )

    def _specialist_part(self, llm_request) -> types.Part:
        declared = set(llm_request.tools_dict or {})
        answered = self._answered_tools(llm_request)
        for name in self._order():
            if name in declared and name not in answered:
                return types.Part.from_function_call(name=name, args={})
        # Work done: hand control back to the coordinator (the only
        # transfer target a specialist is allowed). Without this the
        # run would simply end.
        if TRANSFER_TOOL in declared:
            return types.Part.from_function_call(
                name=TRANSFER_TOOL,
                args={"agent_name": COORDINATOR_NAME},
            )
        return types.Part(
            text="Findings summarised for the investigation report."
        )

    async def generate_content_async(
        self, llm_request, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        if not self._available:
            raise RuntimeError("fake adk model configured unavailable")
        tools = set(llm_request.tools_dict or {})
        # Specialists also see transfer_to_agent (to parent/peers), so
        # role detection keys on the specialist's own function tools:
        # the coordinator is the only agent with transfer_to_agent and
        # no specialist tools.
        specialist_tools = tools & (
            set(_SPECIALIST_TOOL_ORDER)
            | {INTAKE_TOOL, SUMMARY_TOOL, GATE_TOOL}
        )
        if TRANSFER_TOOL in tools and not specialist_tools:
            part = self._coordinator_part(llm_request)
        else:
            part = self._specialist_part(llm_request)
        yield LlmResponse(
            content=types.Content(role="model", parts=[part])
        )
