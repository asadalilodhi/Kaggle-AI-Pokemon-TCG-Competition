"""Heuristic / Rule-based expert agent (Member 1)."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .agent import heuristic_agent

__all__ = ["heuristic_agent"]


def __getattr__(name: str):
    if name == "heuristic_agent":
        from . import agent
        return getattr(agent, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
