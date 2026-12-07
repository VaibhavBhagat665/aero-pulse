"""Pydantic schemas for AERO-PULSE data structures."""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class Subset(str, Enum):
    """C-MAPSS dataset subset."""

    FD001 = "FD001"
    FD002 = "FD002"
    FD003 = "FD003"
    FD004 = "FD004"


class FSMState(str, Enum):
    """FSM triage states."""

    S0_HEALTHY = "S0"
    S1_WATCH = "S1"
    S2_PREVENTIVE = "S2"
    S3_CRITICAL = "S3"
    S4_EXCEPTION = "S4"


class WorkOrderStatus(str, Enum):
    """Work order lifecycle status."""

    OPEN = "OPEN"
    ACKED = "ACKED"
    DONE = "DONE"
    SUPERSEDED = "SUPERSEDED"
    CANCELLED = "CANCELLED"


class FaultMode(str, Enum):
    """Identified fault modes."""

    HPC = "HPC"
    FAN = "FAN/LPC"
    DUAL = "DUAL"
    UNKNOWN = "UNKNOWN"


class TelemetryCycle(BaseModel):
    """Single cycle of telemetry data."""

    subset: Subset
    unit_id: int
    cycle: int
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensor_1: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_5: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_10: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_16: float
    sensor_17: float
    sensor_18: float
    sensor_19: float
    sensor_20: float
    sensor_21: float

    @field_validator("cycle")
    @classmethod
    def cycle_must_be_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("Cycle must be >= 1")
        return v


class Prediction(BaseModel):
    """RUL prediction with uncertainty."""

    subset: Subset
    unit_id: int
    cycle: int
    rul_point: float
    rul_lower: float
    rul_upper: float
    anomaly_score: float
    velocity: float
    model_sha: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ISO13374Layers(BaseModel):
    """ISO 13374 / MIMOSA layer mapping."""

    DA: str = Field(description="Data Acquisition")
    DM: str = Field(description="Data Manipulation")
    SD: str = Field(description="State Detection")
    HA: str = Field(description="Health Assessment")
    PA: str = Field(description="Prognostic Assessment")
    AG: str = Field(description="Advisory Generation")


class WorkOrder(BaseModel):
    """Work order schema (ISO-13374/MIMOSA-aligned)."""

    # Core fields
    wo_id: str
    unit_id: int
    subset: Subset
    cycle: int
    rul_point: float
    conformal_90: List[float] = Field(description="[lower, upper]")
    anomaly: float
    velocity: float
    tier: FSMState
    fault: FaultMode
    shap_top3: List[str]
    action: str
    hitl: bool

    # Metadata
    model_sha: str
    schema_version: str = "1.0"
    created_at: datetime = Field(default_factory=datetime.utcnow)
    state_from: FSMState
    state_to: FSMState
    idempotency_key: str
    status: WorkOrderStatus = WorkOrderStatus.OPEN

    # ISO 13374 mapping
    iso13374: ISO13374Layers

    @field_validator("conformal_90")
    @classmethod
    def validate_conformal(cls, v: List[float]) -> List[float]:
        if len(v) != 2:
            raise ValueError("conformal_90 must be [lower, upper]")
        if v[0] > v[1]:
            raise ValueError("lower bound must be <= upper bound")
        return v

    @field_validator("shap_top3")
    @classmethod
    def validate_shap(cls, v: List[str]) -> List[str]:
        if len(v) != 3:
            raise ValueError("shap_top3 must contain exactly 3 sensors")
        return v


class ModelMetrics(BaseModel):
    """Model evaluation metrics."""

    subset: Subset
    rmse: float
    rmse_capped: float
    mae: float
    s_nasa: float
    r2: float
    late_rate: float
    coverage: float
    mean_width: float
    p50_latency_ms: float
    p99_latency_ms: float


class DriftReport(BaseModel):
    """Drift detection report."""

    timestamp: datetime = Field(default_factory=datetime.utcnow)
    subset: Subset
    drift_flag: bool
    psi_scores: Dict[str, float]
    ks_pvalues: Dict[str, float]
    flagged_sensors: List[str]
    feature_drift_psi: float
    recommendation: str
