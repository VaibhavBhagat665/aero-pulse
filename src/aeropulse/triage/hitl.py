"""
Human-in-the-Loop (HITL) interface for maintenance decisions.

Provides:
- Decision approval workflows
- Expert feedback capture
- Model disagreement resolution
- Confidence threshold gating
- Audit trail for decisions
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from datetime import datetime
from enum import Enum
import json
from pathlib import Path


class DecisionStatus(Enum):
    """Status of a human decision."""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    MODIFIED = "modified"
    ESCALATED = "escalated"


class DecisionType(Enum):
    """Type of decision requiring human input."""
    MAINTENANCE_TIMING = "maintenance_timing"
    FAULT_DIAGNOSIS = "fault_diagnosis"
    WORK_ORDER_PRIORITY = "work_order_priority"
    SPARE_PARTS_ORDER = "spare_parts_order"
    SAFETY_CRITICAL = "safety_critical"


@dataclass
class DecisionRequest:
    """Request for human decision."""
    request_id: str
    timestamp: datetime
    decision_type: DecisionType
    asset_id: str
    
    # Context
    model_recommendation: Dict
    model_confidence: float
    supporting_data: Dict
    
    # Urgency
    urgency: str  # 'low', 'medium', 'high', 'critical'
    deadline: Optional[datetime] = None
    
    # Decision
    status: DecisionStatus = DecisionStatus.PENDING
    human_decision: Optional[Dict] = None
    human_feedback: Optional[str] = None
    decided_by: Optional[str] = None
    decided_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict:
        return {
            'request_id': self.request_id,
            'timestamp': self.timestamp.isoformat(),
            'decision_type': self.decision_type.value,
            'asset_id': self.asset_id,
            'model_recommendation': self.model_recommendation,
            'model_confidence': self.model_confidence,
            'supporting_data': self.supporting_data,
            'urgency': self.urgency,
            'deadline': self.deadline.isoformat() if self.deadline else None,
            'status': self.status.value,
            'human_decision': self.human_decision,
            'human_feedback': self.human_feedback,
            'decided_by': self.decided_by,
            'decided_at': self.decided_at.isoformat() if self.decided_at else None,
        }


@dataclass
class FeedbackRecord:
    """Expert feedback on model predictions."""
    feedback_id: str
    timestamp: datetime
    asset_id: str
    
    # Prediction that triggered feedback
    model_prediction: Dict
    model_version: str
    
    # Expert assessment
    expert_id: str
    was_correct: bool
    actual_outcome: Optional[Dict] = None
    correction: Optional[Dict] = None
    confidence_in_correction: float = 1.0
    
    # Categorization
    error_type: Optional[str] = None  # 'false_positive', 'false_negative', 'timing_error'
    error_severity: Optional[str] = None  # 'minor', 'moderate', 'severe'
    
    notes: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            'feedback_id': self.feedback_id,
            'timestamp': self.timestamp.isoformat(),
            'asset_id': self.asset_id,
            'model_prediction': self.model_prediction,
            'model_version': self.model_version,
            'expert_id': self.expert_id,
            'was_correct': self.was_correct,
            'actual_outcome': self.actual_outcome,
            'correction': self.correction,
            'confidence_in_correction': self.confidence_in_correction,
            'error_type': self.error_type,
            'error_severity': self.error_severity,
            'notes': self.notes,
        }


class HITLManager:
    """
    Manages human-in-the-loop decisions.
    
    Handles:
    - Decision queue management
    - Approval workflows
    - Feedback collection
    - Audit logging
    """
    
    def __init__(self, storage_dir: Path, 
                 auto_approve_threshold: float = 0.95,
                 require_approval_types: List[DecisionType] = None):
        """
        Args:
            storage_dir: Directory for persistent storage
            auto_approve_threshold: Confidence threshold for auto-approval
            require_approval_types: Decision types that always need approval
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        self.auto_approve_threshold = auto_approve_threshold
        self.require_approval_types = require_approval_types or [
            DecisionType.SAFETY_CRITICAL
        ]
        
        self.pending_decisions: Dict[str, DecisionRequest] = {}
        self.completed_decisions: Dict[str, DecisionRequest] = {}
        self.feedback_records: List[FeedbackRecord] = []
        
        self._load_state()
    
    def request_decision(self, decision_type: DecisionType, asset_id: str,
                        model_recommendation: Dict, model_confidence: float,
                        supporting_data: Dict, urgency: str = 'medium',
                        deadline: Optional[datetime] = None) -> DecisionRequest:
        """
        Create a decision request.
        
        Returns:
            DecisionRequest object
        """
        request_id = f"DEC-{datetime.now().strftime('%Y%m%d%H%M%S')}-{asset_id}"
        
        request = DecisionRequest(
            request_id=request_id,
            timestamp=datetime.now(),
            decision_type=decision_type,
            asset_id=asset_id,
            model_recommendation=model_recommendation,
            model_confidence=model_confidence,
            supporting_data=supporting_data,
            urgency=urgency,
            deadline=deadline
        )
        
        # Auto-approve if confidence is high and not safety-critical
        if (model_confidence >= self.auto_approve_threshold and 
            decision_type not in self.require_approval_types):
            request.status = DecisionStatus.APPROVED
            request.human_decision = model_recommendation
            request.decided_by = 'auto'
            request.decided_at = datetime.now()
            self.completed_decisions[request_id] = request
        else:
            self.pending_decisions[request_id] = request
        
        self._save_state()
        
        return request
    
    def get_pending_decisions(self, urgency: Optional[str] = None,
                             decision_type: Optional[DecisionType] = None) -> List[DecisionRequest]:
        """
        Retrieve pending decisions for review.
        
        Args:
            urgency: Filter by urgency level
            decision_type: Filter by decision type
            
        Returns:
            List of pending DecisionRequest objects, sorted by urgency
        """
        decisions = list(self.pending_decisions.values())
        
        if urgency:
            decisions = [d for d in decisions if d.urgency == urgency]
        
        if decision_type:
            decisions = [d for d in decisions if d.decision_type == decision_type]
        
        # Sort by urgency (critical > high > medium > low) and timestamp
        urgency_rank = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
        decisions.sort(key=lambda d: (urgency_rank.get(d.urgency, 2), d.timestamp))
        
        return decisions
    
    def approve_decision(self, request_id: str, decided_by: str,
                        modification: Optional[Dict] = None,
                        feedback: Optional[str] = None):
        """
        Approve a decision request.
        
        Args:
            request_id: ID of the decision request
            decided_by: Identifier of the person approving
            modification: If provided, decision is modified (not just approved)
            feedback: Optional feedback text
        """
        if request_id not in self.pending_decisions:
            raise ValueError(f"Decision {request_id} not found in pending queue")
        
        request = self.pending_decisions[request_id]
        
        if modification:
            request.status = DecisionStatus.MODIFIED
            request.human_decision = modification
        else:
            request.status = DecisionStatus.APPROVED
            request.human_decision = request.model_recommendation
        
        request.decided_by = decided_by
        request.decided_at = datetime.now()
        request.human_feedback = feedback
        
        # Move to completed
        self.completed_decisions[request_id] = request
        del self.pending_decisions[request_id]
        
        self._save_state()
    
    def reject_decision(self, request_id: str, decided_by: str,
                       alternative: Dict, reason: str):
        """
        Reject a decision and provide alternative.
        
        Args:
            request_id: ID of the decision request
            decided_by: Identifier of the person rejecting
            alternative: Alternative decision
            reason: Reason for rejection
        """
        if request_id not in self.pending_decisions:
            raise ValueError(f"Decision {request_id} not found in pending queue")
        
        request = self.pending_decisions[request_id]
        request.status = DecisionStatus.REJECTED
        request.human_decision = alternative
        request.decided_by = decided_by
        request.decided_at = datetime.now()
        request.human_feedback = reason
        
        # Move to completed
        self.completed_decisions[request_id] = request
        del self.pending_decisions[request_id]
        
        self._save_state()
    
    def add_feedback(self, asset_id: str, model_prediction: Dict,
                    model_version: str, expert_id: str, was_correct: bool,
                    actual_outcome: Optional[Dict] = None,
                    correction: Optional[Dict] = None,
                    error_type: Optional[str] = None,
                    error_severity: Optional[str] = None,
                    notes: Optional[str] = None) -> FeedbackRecord:
        """
        Record expert feedback on a prediction.
        
        Args:
            asset_id: Asset identifier
            model_prediction: The prediction being evaluated
            model_version: Model version identifier
            expert_id: Expert providing feedback
            was_correct: Whether the prediction was correct
            actual_outcome: What actually happened
            correction: Corrected prediction
            error_type: Type of error if incorrect
            error_severity: Severity if incorrect
            notes: Additional notes
            
        Returns:
            FeedbackRecord object
        """
        feedback_id = f"FB-{datetime.now().strftime('%Y%m%d%H%M%S')}-{asset_id}"
        
        feedback = FeedbackRecord(
            feedback_id=feedback_id,
            timestamp=datetime.now(),
            asset_id=asset_id,
            model_prediction=model_prediction,
            model_version=model_version,
            expert_id=expert_id,
            was_correct=was_correct,
            actual_outcome=actual_outcome,
            correction=correction,
            error_type=error_type,
            error_severity=error_severity,
            notes=notes
        )
        
        self.feedback_records.append(feedback)
        self._save_state()
        
        return feedback
    
    def get_model_accuracy_stats(self, model_version: Optional[str] = None) -> Dict:
        """
        Calculate model accuracy from feedback.
        
        Args:
            model_version: Filter by model version
            
        Returns:
            Dict with accuracy statistics
        """
        feedbacks = self.feedback_records
        
        if model_version:
            feedbacks = [f for f in feedbacks if f.model_version == model_version]
        
        if not feedbacks:
            return {'n_feedbacks': 0}
        
        n_correct = sum(1 for f in feedbacks if f.was_correct)
        n_total = len(feedbacks)
        
        # Error type distribution
        error_types = {}
        for f in feedbacks:
            if not f.was_correct and f.error_type:
                error_types[f.error_type] = error_types.get(f.error_type, 0) + 1
        
        return {
            'n_feedbacks': n_total,
            'n_correct': n_correct,
            'accuracy': n_correct / n_total,
            'error_types': error_types,
            'recent_feedbacks': [f.to_dict() for f in feedbacks[-10:]]
        }
    
    def export_decisions(self, output_path: Path, 
                        start_date: Optional[datetime] = None,
                        end_date: Optional[datetime] = None):
        """
        Export decisions for audit or analysis.
        
        Args:
            output_path: Path to JSON output file
            start_date: Filter by start date
            end_date: Filter by end date
        """
        decisions = list(self.completed_decisions.values())
        
        if start_date:
            decisions = [d for d in decisions 
                        if d.decided_at and d.decided_at >= start_date]
        
        if end_date:
            decisions = [d for d in decisions 
                        if d.decided_at and d.decided_at <= end_date]
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump([d.to_dict() for d in decisions], f, indent=2)
        
        print(f"Exported {len(decisions)} decisions to {output_path}")
    
    def _save_state(self):
        """Persist state to disk."""
        state = {
            'pending_decisions': {k: v.to_dict() for k, v in self.pending_decisions.items()},
            'completed_decisions': {k: v.to_dict() for k, v in self.completed_decisions.items()},
            'feedback_records': [f.to_dict() for f in self.feedback_records]
        }
        
        with open(self.storage_dir / 'hitl_state.json', 'w') as f:
            json.dump(state, f, indent=2)
    
    def _load_state(self):
        """Load state from disk."""
        state_file = self.storage_dir / 'hitl_state.json'
        
        if not state_file.exists():
            return
        
        with open(state_file, 'r') as f:
            state = json.load(f)
        
        # Reconstruct objects (simplified - full implementation would handle all fields)
        # For now, just load as dicts
        self.pending_decisions = state.get('pending_decisions', {})
        self.completed_decisions = state.get('completed_decisions', {})


class ConfidenceGate:
    """
    Gate decisions based on model confidence.
    
    Routes low-confidence predictions to HITL review.
    """
    
    def __init__(self, hitl_manager: HITLManager,
                 confidence_thresholds: Dict[DecisionType, float] = None):
        """
        Args:
            hitl_manager: HITLManager instance
            confidence_thresholds: Per-decision-type thresholds
        """
        self.hitl = hitl_manager
        
        self.thresholds = confidence_thresholds or {
            DecisionType.MAINTENANCE_TIMING: 0.85,
            DecisionType.FAULT_DIAGNOSIS: 0.90,
            DecisionType.WORK_ORDER_PRIORITY: 0.80,
            DecisionType.SAFETY_CRITICAL: 0.98,
        }
    
    def should_request_human_input(self, decision_type: DecisionType,
                                   confidence: float) -> bool:
        """Check if decision needs human review."""
        threshold = self.thresholds.get(decision_type, 0.90)
        return confidence < threshold
    
    def process_decision(self, decision_type: DecisionType, asset_id: str,
                        recommendation: Dict, confidence: float,
                        supporting_data: Dict, urgency: str = 'medium') -> Dict:
        """
        Process a decision through the confidence gate.
        
        Returns:
            Dict with 'approved' status and 'decision'
        """
        if self.should_request_human_input(decision_type, confidence):
            # Request human decision
            request = self.hitl.request_decision(
                decision_type=decision_type,
                asset_id=asset_id,
                model_recommendation=recommendation,
                model_confidence=confidence,
                supporting_data=supporting_data,
                urgency=urgency
            )
            
            if request.status == DecisionStatus.APPROVED:
                # Auto-approved
                return {'approved': True, 'decision': request.human_decision}
            else:
                # Pending human review
                return {'approved': False, 'pending': True, 'request_id': request.request_id}
        else:
            # High confidence - proceed
            return {'approved': True, 'decision': recommendation}
