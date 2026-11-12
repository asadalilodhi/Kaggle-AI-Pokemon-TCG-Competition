"""Evaluation harness and benchmarking tools."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tournament import run_round_robin_tournament

__all__ = ["run_round_robin_tournament"]


def __getattr__(name: str):
    if name == "run_round_robin_tournament":
        from . import tournament
        return getattr(tournament, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
