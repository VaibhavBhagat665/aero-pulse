"""
AERO-PULSE: Regime-Aware Hybrid RUL Prognostics Engine

A production-ready remaining useful life prediction system with deterministic
FSM triage and closed-loop MLOps for turbofan engines.
"""

from importlib import import_module

__version__ = "0.1.0"
__author__ = "AERO-PULSE Team"
__email__ = "team@aeropulse.local"

__all__ = ["config", "schemas", "utils", "__version__"]


def __getattr__(name: str):
    if name in {"config", "schemas", "utils"}:
        module = import_module(f".{name}", __name__)
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
