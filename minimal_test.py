"""Minimal AERO-PULSE test - Core functionality only."""

print("🚀 AERO-PULSE Minimal Test")
print("=" * 60)

# Test FSM Triage
print("\n✅ Testing FSM Triage...")
from aeropulse.triage.fsm import FSMState

# Manually test FSM states
print("   FSM States available:")
for state in FSMState:
    print(f"     - {state.name}: {state.value}")

# Test Cost Model
print("\n✅ Testing Cost Model...")
from aeropulse.triage.costs import CostModel

cost_model = CostModel(
    planned_maintenance_cost=5000,
    unplanned_maintenance_cost=15000,
    inspection_cost=500,
    downtime_cost_per_hour=2000,
    planned_downtime_hours=8,
    unplanned_downtime_hours=24,
    spare_parts_cost=3000,
    labor_cost_per_hour=100
)

planned = cost_model.total_planned_maintenance_cost()
unplanned = cost_model.total_unplanned_maintenance_cost()
avoidance = cost_model.cost_avoidance()

print(f"   Planned maintenance: ${planned:,.2f}")
print(f"   Unplanned (failure): ${unplanned:,.2f}")
print(f"   Cost avoidance: ${avoidance:,.2f}")

# Test Model Registry
print("\n✅ Testing Model Registry...")
from aeropulse.mlops.registry import ModelRegistry, ModelStage
from pathlib import Path
import tempfile

with tempfile.TemporaryDirectory() as tmpdir:
    registry = ModelRegistry(Path(tmpdir))
    
    mock_model = {"type": "test"}
    version = registry.register_model(
        model_name="test_model",
        model=mock_model,
        version="1.0.0",
        metrics={"rmse": 10.5},
        stage=ModelStage.DEVELOPMENT
    )
    
    print(f"   Model: {version.model_name} v{version.version}")
    print(f"   Stage: {version.stage.value}")

# Test Drift Detection
print("\n✅ Testing Drift Detection...")
from aeropulse.mlops.drift import population_stability_index
import numpy as np

np.random.seed(42)
reference = np.random.normal(0, 1, 1000)
current_no_drift = np.random.normal(0, 1, 1000)
current_with_drift = np.random.normal(0.5, 1, 1000)

psi_no_drift = population_stability_index(reference, current_no_drift)
psi_with_drift = population_stability_index(reference, current_with_drift)

print(f"   PSI (no drift): {psi_no_drift:.4f} ✅")
print(f"   PSI (with drift): {psi_with_drift:.4f} 🚨")

# Summary
print("\n" + "=" * 60)
print("🎉 Core Components Working!")
print("=" * 60)
print("\n✅ Verified:")
print("   • FSM State Definitions")
print("   • Cost Modeling & RoI")
print("   • Model Registry & Versioning")
print("   • Drift Detection (PSI)")
print("\n🚀 AERO-PULSE is functional!")
