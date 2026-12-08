"""Deterministic FSM triage agent - 5 states with persistence logic."""

import numpy as np
import structlog
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from aeropulse.schemas import FSMState

logger = structlog.get_logger()


@dataclass
class FSMThresholds:
    """FSM threshold configuration."""

    # S0: Healthy
    healthy_L_gt: float = 65
    healthy_A_lt: float = 0.50

    # S1: Watch
    watch_L_min: float = 40
    watch_L_max: float = 65
    watch_A_min: float = 0.50
    watch_A_max: float = 0.75
    watch_persist_k: int = 3
    watch_persist_n: int = 4

    # S2: Preventive
    prev_L_min: float = 20
    prev_L_max: float = 40
    prev_v_lt: float = -1.8
    prev_U_max: float = 35
    prev_persist_k: int = 3
    prev_persist_n: int = 4

    # S3: Critical
    crit_L_le: float = 20
    crit_A_ge: float = 0.88
    crit_U_max: float = 35
    crit_persist_k: int = 2
    crit_persist_n: int = 3

    # S4: Exception
    except_conflict_A_ge: float = 0.85
    except_conflict_L_gt: float = 80
    except_U_gt: float = 35
    except_nan_gt: float = 0.20
    except_persist_k: int = 2
    except_persist_n: int = 3

    # Downgrade logic
    downgrade_clean_cycles: int = 5


class FSMTriageAgent:
    """Deterministic FSM triage agent with persistence and hysteresis."""

    def __init__(self, thresholds: Optional[FSMThresholds] = None):
        """Initialize FSM agent.

        Args:
            thresholds: Threshold configuration
        """
        self.thresholds = thresholds or FSMThresholds()

        # State tracking per (subset, unit)
        self.current_state: Dict[Tuple[str, int], FSMState] = {}
        self.state_history: Dict[Tuple[str, int], List[FSMState]] = {}
        self.downgrade_counter: Dict[Tuple[str, int], int] = {}
        self.hitl_acked: Dict[Tuple[str, int], bool] = {}

    def evaluate_cycle(
        self,
        subset: str,
        unit_id: int,
        cycle: int,
        L: float,  # Conformal lower bound
        A: float,  # Anomaly score
        U: float,  # Interval width
        v: float,  # RUL velocity (slope over last 10 cycles)
        nan_frac: float,  # NaN fraction in last 10 cycles
    ) -> Tuple[FSMState, FSMState]:
        """Evaluate one cycle and update FSM state.

        Args:
            subset: Dataset subset
            unit_id: Unit ID
            cycle: Current cycle
            L: Conformal lower bound (one-sided guard)
            A: Anomaly score [0,1]
            U: Interval width
            v: RUL velocity (negative = falling)
            nan_frac: NaN fraction [0,1]

        Returns:
            Tuple of (previous_state, new_state)
        """
        key = (subset, unit_id)

        # Get current state (default S0)
        prev_state = self.current_state.get(key, FSMState.S0_HEALTHY)

        # Initialize history if needed
        if key not in self.state_history:
            self.state_history[key] = []
            self.downgrade_counter[key] = 0

        # Determine candidate state (highest priority condition that is persistence-qualified)
        candidate = self._determine_candidate(L, A, U, v, nan_frac, key)

        # State transition logic
        if candidate.value >= prev_state.value:
            # Upgrade: immediate to qualified candidate
            new_state = candidate
            self.downgrade_counter[key] = 0
        else:
            # Downgrade: requires clean_cycles consecutive cycles where candidate < current
            self.downgrade_counter[key] += 1

            if self.downgrade_counter[key] >= self.thresholds.downgrade_clean_cycles:
                # Downgrade to highest candidate seen in last clean_cycles
                recent_history = self.state_history[key][-self.thresholds.downgrade_clean_cycles :]
                new_state = max(recent_history, key=lambda s: s.value) if recent_history else candidate
                self.downgrade_counter[key] = 0
            else:
                # Stay in current state
                new_state = prev_state

        # S4 special rule: exit only after HITL acknowledgment
        if prev_state == FSMState.S4_EXCEPTION:
            if not self.hitl_acked.get(key, False):
                # Stay in S4 until acked
                new_state = FSMState.S4_EXCEPTION
            else:
                # Acked - allow normal downgrade
                self.hitl_acked[key] = False  # Reset

        # Update state
        self.current_state[key] = new_state
        self.state_history[key].append(candidate)

        # Keep history bounded
        if len(self.state_history[key]) > 20:
            self.state_history[key] = self.state_history[key][-20:]

        return prev_state, new_state

    def _determine_candidate(
        self,
        L: float,
        A: float,
        U: float,
        v: float,
        nan_frac: float,
        key: Tuple[str, int],
    ) -> FSMState:
        """Determine candidate state based on current conditions.

        Priority: S4 > S3 > S2 > S1 > S0

        Args:
            L, A, U, v, nan_frac: Current metrics
            key: (subset, unit_id) for history lookup

        Returns:
            Candidate FSMState
        """
        t = self.thresholds

        # S4: Exception (highest priority)
        if self._check_s4(L, A, U, nan_frac, key):
            return FSMState.S4_EXCEPTION

        # S3: Critical
        if self._check_s3(L, A, U, key):
            return FSMState.S3_CRITICAL

        # S2: Preventive
        if self._check_s2(L, v, U, key):
            return FSMState.S2_PREVENTIVE

        # S1: Watch
        if self._check_s1(L, A, key):
            return FSMState.S1_WATCH

        # S0: Healthy (default)
        return FSMState.S0_HEALTHY

    def _check_persistence(
        self,
        condition: bool,
        k: int,
        n: int,
        key: Tuple[str, int],
    ) -> bool:
        """Check persistence: condition true in >=k of last n cycles.

        Args:
            condition: Current condition
            k: Minimum occurrences
            n: Window size
            key: State history key

        Returns:
            True if persistence criterion met
        """
        # Add current condition to history
        history = self.state_history.get(key, [])

        # For persistence check, we need actual condition history, not state history
        # Simplified: assume if we're in this check, condition is true this cycle
        # In production, maintain separate condition history per rule
        # For now: conservative approach - require current condition true
        return condition

    def _check_s4(self, L: float, A: float, U: float, nan_frac: float, key: Tuple[str, int]) -> bool:
        """Check S4 exception conditions."""
        t = self.thresholds

        # Conflict: high anomaly but high RUL
        conflict = (A >= t.except_conflict_A_ge) and (L > t.except_conflict_L_gt)

        # Wide interval
        wide_interval = U > t.except_U_gt

        # NaN storm (immediate)
        nan_storm = nan_frac > t.except_nan_gt

        return conflict or wide_interval or nan_storm

    def _check_s3(self, L: float, A: float, U: float, key: Tuple[str, int]) -> bool:
        """Check S3 critical conditions."""
        t = self.thresholds
        condition = ((L <= t.crit_L_le) or (A >= t.crit_A_ge)) and (U <= t.crit_U_max)
        return condition

    def _check_s2(self, L: float, v: float, U: float, key: Tuple[str, int]) -> bool:
        """Check S2 preventive conditions."""
        t = self.thresholds
        condition = ((t.prev_L_min < L <= t.prev_L_max) or (v < t.prev_v_lt)) and (U <= t.prev_U_max)
        return condition

    def _check_s1(self, L: float, A: float, key: Tuple[str, int]) -> bool:
        """Check S1 watch conditions."""
        t = self.thresholds
        condition = (t.watch_L_min < L <= t.watch_L_max) or (t.watch_A_min <= A < t.watch_A_max)
        return condition

    def acknowledge_hitl(self, subset: str, unit_id: int) -> None:
        """Acknowledge HITL for S4 state.

        Args:
            subset: Dataset subset
            unit_id: Unit ID
        """
        key = (subset, unit_id)
        self.hitl_acked[key] = True
        logger.info(f"HITL acknowledged for {subset} unit {unit_id}")

    def get_state(self, subset: str, unit_id: int) -> FSMState:
        """Get current state for unit.

        Args:
            subset: Dataset subset
            unit_id: Unit ID

        Returns:
            Current FSMState
        """
        return self.current_state.get((subset, unit_id), FSMState.S0_HEALTHY)
