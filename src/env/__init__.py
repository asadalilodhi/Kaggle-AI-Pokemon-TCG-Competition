"""Environment wrappers and local match runners."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .local_runner import run_local_match, run_bo3_match

__all__ = ["run_local_match", "run_bo3_match"]


def __getattr__(name: str):
    if name in ("run_local_match", "run_bo3_match"):
        from . import local_runner
        return getattr(local_runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
