"""AgentScope SDK - send agent traces to an AgentScope Lite server."""
from agentscope_sdk.client import AgentScope, Span, Trace, current_span, current_trace, observe

__all__ = ["AgentScope", "Trace", "Span", "observe", "current_trace", "current_span"]
__version__ = "0.1.0"
