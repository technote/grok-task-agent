"""grok-task-agent: a small, safety-first research agent powered by Grok tool calling."""

__version__ = "0.1.0"

from .agent import Agent, AgentResult, StepLimitExceeded
from .client import ChatResponse, GrokAPIError, GrokClient
from .tools import ToolBox, ToolResult

__all__ = [
    "Agent",
    "AgentResult",
    "ChatResponse",
    "GrokAPIError",
    "GrokClient",
    "StepLimitExceeded",
    "ToolBox",
    "ToolResult",
    "__version__",
]
