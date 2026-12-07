"""
AERO-PULSE: Regime-Aware Hybrid RUL Prognostics Engine

A production-ready remaining useful life prediction system with deterministic
FSM triage and closed-loop MLOps for turbofan engines.
"""

__version__ = "0.1.0"
__author__ = "AERO-PULSE Team"
__email__ = "team@aeropulse.local"

from aeropulse import config, schemas, utils

__all__ = ["config", "schemas", "utils", "__version__"]
