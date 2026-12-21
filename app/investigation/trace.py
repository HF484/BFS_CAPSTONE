"""Uniform run trace shared by all investigation runtimes.

Every runtime records the same event shape so the framework comparison
can diff them:

    {"seq", "kind": "step"|"tool_call"|"model_call", "name",
     "recorded_at", "latency_ms", "detail"}

Latency is measured where it is meaningful (tool calls, agent steps);
model_call entries may carry no latency when the framework does not
expose per-call timing.
"""

from datetime import datetime, timezone


class TraceRecorder:
    """Ordered collector; one instance per run/resume invocation."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self._seq = 0

    def record(
        self,
        kind: str,
        name: str,
        latency_ms: float | None = None,
        detail: dict | None = None,
    ) -> None:
        self._seq += 1
        self.events.append({
            "seq": self._seq,
            "kind": kind,
            "name": name,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
            "detail": detail or {},
        })
