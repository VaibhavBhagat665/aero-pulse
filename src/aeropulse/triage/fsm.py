"""Deterministic FSM triage agent - 5 states with persistence logic."""

from collections import deque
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
        self.rule_history = {}
        self.decision_reason: Dict[Tuple[str, int], str] = {}
        self.hitl_acked: Dict[Tuple[str, int], bool] = {}

    def evaluate_cycle(
        self,
        subset: str,
        unit_id: int,
        cycle: int,
        L: float,  # Prediction lower bound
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
            L: Prediction lower bound (one-sided guard)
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
        candidate, reason = self._determine_candidate(L, A, U, v, nan_frac, key)
        awaiting_review = prev_state == FSMState.S4_EXCEPTION and not self.hitl_acked.get(key, False)

        # State transition logic
        if candidate.value >= prev_state.value:
            # Upgrade: immediate to qualified candidate
            new_state = candidate
            self.downgrade_counter[key] = 0
        else:
            # Downgrade: requires clean_cycles consecutive cycles where candidate < current
            clean_cycles = self.thresholds.downgrade_clean_cycles
            self.downgrade_counter[key] = min(self.downgrade_counter[key] + 1, clean_cycles)

            if self.downgrade_counter[key] >= clean_cycles and not awaiting_review:
                # Downgrade to highest candidate seen in last clean_cycles
                recent_history = (self.state_history[key] + [candidate])[-clean_cycles:]
                new_state = max(recent_history, key=lambda s: s.value)
                reason = f'Downgraded after {clean_cycles} consecutive cycles below {prev_state.value}.'
                self.downgrade_counter[key] = 0
            else:
                # Stay in current state
                new_state = prev_state
                reason = (f'{candidate.value} qualified. Holding {prev_state.value} until '
                          f'{self.thresholds.downgrade_clean_cycles} consecutive lower cycles.')

        # S4 special rule: exit only after HITL acknowledgment
        if prev_state == FSMState.S4_EXCEPTION:
            if awaiting_review:
                # Stay in S4 until acked
                new_state = FSMState.S4_EXCEPTION
                if candidate != FSMState.S4_EXCEPTION:
                    reason = 'Holding S4 until human review is acknowledged.'
            elif new_state != FSMState.S4_EXCEPTION:
                self.hitl_acked[key] = False

        # Update state
        self.decision_reason[key] = reason
        self.current_state[key] = new_state
        self.state_history[key].append(candidate)

        # Keep history bounded
        history_limit = max(20, self.thresholds.downgrade_clean_cycles)
        if len(self.state_history[key]) > history_limit:
            self.state_history[key] = self.state_history[key][-history_limit:]

        return prev_state, new_state

    def _determine_candidate(
        self,
        L: float,
        A: float,
        U: float,
        v: float,
        nan_frac: float,
        key: Tuple[str, int],
    ) -> Tuple[FSMState, str]:
        t = self.thresholds
        conflict = A >= t.except_conflict_A_ge and L > t.except_conflict_L_gt
        wide = U > t.except_U_gt
        rules = (
            (FSMState.S4_EXCEPTION, conflict or wide, t.except_persist_k, t.except_persist_n,
             "Anomaly conflicts with the life estimate or the prediction interval is too wide"),
            (FSMState.S3_CRITICAL, (L <= t.crit_L_le or A >= t.crit_A_ge) and U <= t.crit_U_max,
             t.crit_persist_k, t.crit_persist_n, "Low life estimate or high anomaly with an acceptable interval"),
            (FSMState.S2_PREVENTIVE, (t.prev_L_min < L <= t.prev_L_max or v < t.prev_v_lt) and U <= t.prev_U_max,
             t.prev_persist_k, t.prev_persist_n, "Life estimate is in the preventive range or declining rapidly"),
            (FSMState.S1_WATCH, t.watch_L_min < L <= t.watch_L_max or t.watch_A_min <= A < t.watch_A_max,
             t.watch_persist_k, t.watch_persist_n, "Life estimate or anomaly score is in the watch range"),
        )
        qualified = []
        for state, condition, required, window, explanation in rules:
            history = self.rule_history.setdefault((key, state), deque(maxlen=window))
            history.append(condition)
            matches = sum(history)
            if matches >= required:
                qualified.append((state, f"{explanation} ({matches} of the last {window} cycles)."))

        if nan_frac > t.except_nan_gt:
            return FSMState.S4_EXCEPTION, "Sensor missingness exceeded the immediate exception threshold."
        if qualified:
            return qualified[0]
        return FSMState.S0_HEALTHY, "No higher state met its rule and persistence requirement."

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
