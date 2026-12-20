"""Read-only evidence tools.

Each tool returns an EvidenceResult with a status of FOUND, NOT_FOUND or
UNAVAILABLE plus the raw evidence data and the source record IDs used.
Tools never guess missing data and never invent policy text at runtime.
"""

from app.evidence.base import EvidenceResult, EvidenceTool
from app.evidence.devices import DeviceEvidenceTool
from app.evidence.history import CustomerHistoryTool
from app.evidence.policy import PolicyLookupTool
from app.evidence.transactions import TransactionEvidenceTool

__all__ = [
    "EvidenceResult",
    "EvidenceTool",
    "TransactionEvidenceTool",
    "DeviceEvidenceTool",
    "CustomerHistoryTool",
    "PolicyLookupTool",
]
