"""Work order generation and management."""

import hashlib
from datetime import datetime
from typing import List, Optional

import structlog
from pydantic import BaseModel, Field

from aeropulse.schemas import FSMState, FaultMode, ISO13374Layers, WorkOrder, WorkOrderStatus

logger = structlog.get_logger()


class WorkOrderGenerator:
    """Generate ISO-13374/MIMOSA-aligned work orders."""

    def __init__(self):
        """Initialize work order generator."""
        self.active_orders = {}  # (unit_id, tier) -> wo_id

    def generate_work_order(
        self,
        unit_id: int,
        subset: str,
        cycle: int,
        rul_point: float,
        conformal_90: List[float],
        anomaly: float,
        velocity: float,
        state_from: FSMState,
        state_to: FSMState,
        shap_top3: List[str],
        fault: FaultMode,
        model_sha: str,
    ) -> Optional[WorkOrder]:
        """Generate work order on tier transition.

        Args:
            unit_id: Unit ID
            subset: Dataset subset
            cycle: Current cycle
            rul_point: Point RUL prediction
            conformal_90: [lower, upper] bounds
            anomaly: Anomaly score
            velocity: RUL velocity
            state_from: Previous FSM state
            state_to: New FSM state
            shap_top3: Top-3 SHAP sensors
            fault: Fault mode
            model_sha: Model hash

        Returns:
            WorkOrder if transition warrants one, else None
        """
        # Only create WO on transitions to S2, S3, or S4
        if state_to not in [FSMState.S2_PREVENTIVE, FSMState.S3_CRITICAL, FSMState.S4_EXCEPTION]:
            return None

        # Check idempotency: one open WO per unit+tier
        key = (unit_id, state_to)
        if key in self.active_orders:
            logger.debug(f"Work order already exists for unit {unit_id} tier {state_to}")
            return None

        # Generate idempotency key
        idempotency_key = self._generate_idempotency_key(unit_id, state_to, cycle)

        # Generate WO ID
        wo_id = f"WO-{subset}-{unit_id:04d}-{state_to.value}-{cycle:05d}"

        # Determine action
        action = self._get_action(state_to, rul_point)

        # Create work order
        wo = WorkOrder(
            wo_id=wo_id,
            unit_id=unit_id,
            subset=subset,
            cycle=cycle,
            rul_point=rul_point,
            conformal_90=conformal_90,
            anomaly=anomaly,
            velocity=velocity,
            tier=state_to,
            fault=fault,
            shap_top3=shap_top3,
            action=action,
            hitl=state_to == FSMState.S4_EXCEPTION,
            model_sha=model_sha,
            state_from=state_from,
            state_to=state_to,
            idempotency_key=idempotency_key,
            status=WorkOrderStatus.OPEN,
            iso13374=self._map_iso13374(),
        )

        # Track active order
        self.active_orders[key] = wo_id

        logger.info(f"Generated work order: {wo_id} (tier {state_to.value})")
        return wo

    def _generate_idempotency_key(self, unit_id: int, tier: FSMState, cycle: int) -> str:
        """Generate idempotency key.

        Args:
            unit_id: Unit ID
            tier: FSM tier
            cycle: Cycle number

        Returns:
            Idempotency key
        """
        # Include cycle to make keys unique per episode
        episode = cycle // 100  # Rough episode grouping
        raw = f"{unit_id}_{tier.value}_{episode}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _get_action(self, tier: FSMState, rul_point: float) -> str:
        """Get recommended action for tier.

        Args:
            tier: FSM tier
            rul_point: Point RUL estimate

        Returns:
            Action string
        """
        actions = {
            FSMState.S2_PREVENTIVE: f"Schedule overhaul within {min(int(rul_point * 0.8), 15)} cycles",
            FSMState.S3_CRITICAL: "Immediate action required: operational derate or dispatch hold",
            FSMState.S4_EXCEPTION: "HITL review required: data quality or model uncertainty issue",
        }
        return actions.get(tier, "Monitor")

    def _map_iso13374(self) -> ISO13374Layers:
        """Map AERO-PULSE pipeline to ISO-13374 layers.

        Returns:
            ISO13374Layers mapping
        """
        return ISO13374Layers(
            DA="Raw telemetry ingestion (io.loaders)",
            DM="Feature engineering pipeline (features.*)",
            SD="Anomaly baseline detector (anomaly.baseline)",
            HA="RUL prediction models (models.lgbm, models.tcn_bilstm)",
            PA="Conformal prediction (models.conformal)",
            AG="FSM triage agent (triage.fsm)",
        )

    def close_work_order(self, unit_id: int, tier: FSMState) -> None:
        """Close active work order.

        Args:
            unit_id: Unit ID
            tier: FSM tier
        """
        key = (unit_id, tier)
        if key in self.active_orders:
            del self.active_orders[key]
            logger.info(f"Closed work order for unit {unit_id} tier {tier.value}")

    def supersede_work_order(self, unit_id: int, old_tier: FSMState, new_tier: FSMState) -> None:
        """Supersede lower-tier work order with higher-tier one.

        Args:
            unit_id: Unit ID
            old_tier: Old tier
            new_tier: New tier
        """
        if new_tier.value > old_tier.value:
            self.close_work_order(unit_id, old_tier)
            logger.info(f"Superseded tier {old_tier.value} with {new_tier.value}")
