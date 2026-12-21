"""Framework-independent investigation layer.

The InvestigationResult schema, the deterministic priority/route rules and
the InvestigationRuntime interface here are shared by every agent runtime
(LangGraph today, Google ADK next). Nothing in this package imports a
graph/agent framework.
"""
