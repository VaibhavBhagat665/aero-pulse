"""
Cost modeling and RoI calculation for predictive maintenance.

Provides:
- Maintenance cost estimation
- Failure cost modeling
- RoI calculation for PdM programs
- Cost-benefit analysis
- NPV and payback period
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
from datetime import datetime, timedelta


@dataclass
class CostModel:
    """Cost parameters for maintenance decisions."""
    
    # Direct costs
    planned_maintenance_cost: float  # Scheduled maintenance
    unplanned_maintenance_cost: float  # Reactive maintenance (failure)
    inspection_cost: float  # Inspection/monitoring
    
    # Operational costs
    downtime_cost_per_hour: float  # Revenue loss during downtime
    planned_downtime_hours: float  # Typical planned maintenance duration
    unplanned_downtime_hours: float  # Typical failure repair duration
    
    # Parts and labor
    spare_parts_cost: float  # Average parts cost
    labor_cost_per_hour: float  # Technician hourly rate
    
    # Indirect costs
    safety_incident_cost: float = 0.0  # Cost of potential safety incident
    environmental_incident_cost: float = 0.0  # Environmental damage cost
    reputation_cost: float = 0.0  # Brand damage from failure
    
    # Probabilities
    safety_incident_probability: float = 0.01  # P(safety incident | failure)
    
    def total_planned_maintenance_cost(self) -> float:
        """Total cost of planned maintenance."""
        return (self.planned_maintenance_cost + 
                self.spare_parts_cost +
                self.downtime_cost_per_hour * self.planned_downtime_hours)
    
    def total_unplanned_maintenance_cost(self) -> float:
        """Total cost of reactive maintenance (failure)."""
        base_cost = (self.unplanned_maintenance_cost + 
                    self.spare_parts_cost * 1.5 +  # Rush orders, damaged parts
                    self.downtime_cost_per_hour * self.unplanned_downtime_hours)
        
        # Add expected incident costs
        expected_safety_cost = self.safety_incident_cost * self.safety_incident_probability
        
        return base_cost + expected_safety_cost
    
    def cost_avoidance(self) -> float:
        """Cost avoided by preventing a failure."""
        return self.total_unplanned_maintenance_cost() - self.total_planned_maintenance_cost()


def estimate_maintenance_cost(rul: float, rul_threshold: float,
                             cost_model: CostModel,
                             maintenance_window_days: int = 30) -> Dict[str, float]:
    """
    Estimate maintenance cost based on RUL.
    
    Args:
        rul: Remaining useful life (cycles)
        rul_threshold: Threshold for triggering maintenance
        cost_model: Cost parameters
        maintenance_window_days: Planning window for scheduled maintenance
        
    Returns:
        Dict with cost breakdown
    """
    # Decision: maintain now or wait?
    if rul <= rul_threshold:
        # Maintenance recommended
        maintenance_type = 'planned'
        total_cost = cost_model.total_planned_maintenance_cost()
        
        # Urgency multiplier (less time = higher cost)
        urgency = max(0, (rul_threshold - rul) / rul_threshold)
        urgency_premium = urgency * 0.2 * total_cost  # Up to 20% premium for rush
        
        total_cost += urgency_premium
        
    else:
        # Can wait - estimate cost of waiting vs acting now
        maintenance_type = 'deferred'
        
        # Risk of failure before next scheduled maintenance
        cycles_until_maintenance = maintenance_window_days
        failure_probability = 1 - (rul / (rul + cycles_until_maintenance))
        
        expected_cost = (
            (1 - failure_probability) * cost_model.total_planned_maintenance_cost() +
            failure_probability * cost_model.total_unplanned_maintenance_cost()
        )
        
        total_cost = expected_cost
    
    return {
        'maintenance_type': maintenance_type,
        'total_cost': total_cost,
        'rul': rul,
        'threshold': rul_threshold,
        'cost_avoidance': cost_model.cost_avoidance() if maintenance_type == 'planned' else 0
    }


def calculate_pdm_roi(baseline_costs: Dict, pdm_costs: Dict,
                     program_investment: float, years: int = 5,
                     discount_rate: float = 0.08) -> Dict[str, float]:
    """
    Calculate RoI for predictive maintenance program.
    
    Args:
        baseline_costs: Annual costs without PdM
            - 'maintenance': Total maintenance costs
            - 'downtime': Downtime costs
            - 'failures': Failure-related costs
        pdm_costs: Annual costs with PdM
            - 'maintenance': PdM maintenance costs
            - 'downtime': PdM downtime costs
            - 'monitoring': Monitoring/sensor costs
            - 'software': Software/analytics costs
        program_investment: Initial investment (sensors, software, training)
        years: Time horizon for analysis
        discount_rate: Discount rate for NPV
        
    Returns:
        Dict with RoI metrics
    """
    # Annual savings
    baseline_annual = sum(baseline_costs.values())
    pdm_annual = sum(pdm_costs.values())
    annual_savings = baseline_annual - pdm_annual
    
    # NPV calculation
    cash_flows = [-program_investment]  # Year 0
    
    for year in range(1, years + 1):
        cash_flows.append(annual_savings)
    
    npv = sum(cf / (1 + discount_rate) ** i for i, cf in enumerate(cash_flows))
    
    # Payback period
    cumulative = -program_investment
    payback_period = None
    
    for year in range(1, years + 1):
        cumulative += annual_savings
        if cumulative >= 0 and payback_period is None:
            # Linear interpolation for fractional year
            prev_cumulative = cumulative - annual_savings
            payback_period = year - 1 + (-prev_cumulative / annual_savings)
            break
    
    # RoI percentage
    total_savings = annual_savings * years
    roi_pct = ((total_savings - program_investment) / program_investment) * 100
    
    return {
        'npv': npv,
        'payback_period_years': payback_period,
        'roi_percent': roi_pct,
        'annual_savings': annual_savings,
        'total_savings': total_savings,
        'investment': program_investment,
        'break_even': npv >= 0
    }


def optimize_maintenance_schedule(rul_predictions: np.ndarray,
                                 rul_thresholds: np.ndarray,
                                 cost_model: CostModel,
                                 max_concurrent_maintenance: int = 2) -> List[Dict]:
    """
    Optimize maintenance schedule across multiple assets.
    
    Args:
        rul_predictions: RUL for each asset
        rul_thresholds: Threshold for each asset
        cost_model: Cost parameters
        max_concurrent_maintenance: Max assets in maintenance simultaneously
        
    Returns:
        List of maintenance recommendations sorted by priority
    """
    recommendations = []
    
    for idx, (rul, threshold) in enumerate(zip(rul_predictions, rul_thresholds)):
        cost_est = estimate_maintenance_cost(rul, threshold, cost_model)
        
        # Priority score (lower RUL and higher cost avoidance = higher priority)
        urgency_score = max(0, (threshold - rul) / threshold)
        cost_score = cost_est['cost_avoidance'] / cost_model.cost_avoidance()
        
        priority_score = 0.6 * urgency_score + 0.4 * cost_score
        
        recommendations.append({
            'asset_id': f'asset_{idx}',
            'rul': rul,
            'threshold': threshold,
            'priority_score': priority_score,
            'cost_estimate': cost_est,
            'recommended': rul <= threshold
        })
    
    # Sort by priority
    recommendations.sort(key=lambda x: x['priority_score'], reverse=True)
    
    # Group into maintenance windows
    immediate = [r for r in recommendations if r['recommended']][:max_concurrent_maintenance]
    deferred = [r for r in recommendations if not r['recommended']]
    
    return immediate + deferred


@dataclass
class LifecycleCostAnalysis:
    """Full lifecycle cost analysis for an asset."""
    
    asset_id: str
    acquisition_cost: float
    expected_lifetime_years: float
    
    # Operating costs (annual)
    energy_cost: float
    routine_maintenance_cost: float
    
    # PdM costs
    sensor_cost: float
    monitoring_cost_annual: float
    
    # Maintenance history
    maintenance_events: List[Dict]
    
    def total_cost_of_ownership(self, with_pdm: bool = True) -> float:
        """Calculate total cost of ownership."""
        tco = self.acquisition_cost
        
        # Operating costs
        tco += (self.energy_cost + self.routine_maintenance_cost) * self.expected_lifetime_years
        
        # Historical maintenance
        for event in self.maintenance_events:
            tco += event.get('cost', 0)
        
        # PdM costs
        if with_pdm:
            tco += self.sensor_cost
            tco += self.monitoring_cost_annual * self.expected_lifetime_years
        
        return tco
    
    def cost_per_operating_hour(self, operating_hours_per_year: float,
                                with_pdm: bool = True) -> float:
        """Calculate cost per operating hour."""
        tco = self.total_cost_of_ownership(with_pdm)
        total_hours = operating_hours_per_year * self.expected_lifetime_years
        return tco / total_hours


def compare_maintenance_strategies(asset_id: str, rul_predictions: np.ndarray,
                                  cost_model: CostModel, 
                                  strategies: Dict[str, Dict]) -> Dict[str, Dict]:
    """
    Compare different maintenance strategies.
    
    Args:
        asset_id: Asset identifier
        rul_predictions: RUL predictions over time
        cost_model: Cost model
        strategies: Dict of strategy configs
            - 'reactive': Wait for failure
            - 'preventive': Fixed schedule
            - 'predictive': RUL-based
            
    Returns:
        Dict comparing total costs and downtimes
    """
    results = {}
    
    # Reactive strategy
    reactive_config = strategies.get('reactive', {})
    failure_rate = reactive_config.get('annual_failure_rate', 0.3)
    n_years = len(rul_predictions) / 365
    
    reactive_cost = (
        cost_model.total_unplanned_maintenance_cost() * failure_rate * n_years
    )
    
    results['reactive'] = {
        'total_cost': reactive_cost,
        'downtime_hours': cost_model.unplanned_downtime_hours * failure_rate * n_years,
        'failure_risk': 'high'
    }
    
    # Preventive strategy
    preventive_config = strategies.get('preventive', {})
    maintenance_interval_days = preventive_config.get('interval_days', 180)
    n_maintenance_events = int(n_years * 365 / maintenance_interval_days)
    
    preventive_cost = (
        cost_model.total_planned_maintenance_cost() * n_maintenance_events +
        cost_model.total_unplanned_maintenance_cost() * 0.1 * n_years  # Residual failures
    )
    
    results['preventive'] = {
        'total_cost': preventive_cost,
        'downtime_hours': cost_model.planned_downtime_hours * n_maintenance_events,
        'failure_risk': 'low'
    }
    
    # Predictive strategy
    predictive_config = strategies.get('predictive', {})
    rul_threshold = predictive_config.get('rul_threshold', 30)
    
    # Count maintenance events (RUL crosses threshold)
    n_pdm_events = np.sum(rul_predictions <= rul_threshold)
    
    predictive_cost = (
        cost_model.total_planned_maintenance_cost() * n_pdm_events +
        cost_model.inspection_cost * len(rul_predictions) / 7 +  # Weekly monitoring
        cost_model.total_unplanned_maintenance_cost() * 0.02 * n_years  # Very low failure rate
    )
    
    results['predictive'] = {
        'total_cost': predictive_cost,
        'downtime_hours': cost_model.planned_downtime_hours * n_pdm_events,
        'failure_risk': 'very_low'
    }
    
    # Rank strategies
    ranked = sorted(results.items(), key=lambda x: x[1]['total_cost'])
    
    best_strategy = ranked[0][0]
    cost_savings = results['reactive']['total_cost'] - results[best_strategy]['total_cost']
    
    return {
        'strategies': results,
        'best_strategy': best_strategy,
        'cost_savings_vs_reactive': cost_savings,
        'savings_percent': (cost_savings / results['reactive']['total_cost']) * 100
    }


def sensitivity_analysis(cost_model: CostModel, 
                        param_name: str,
                        param_range: np.ndarray) -> List[Dict]:
    """
    Perform sensitivity analysis on cost parameters.
    
    Args:
        cost_model: Base cost model
        param_name: Parameter to vary
        param_range: Array of parameter values to test
        
    Returns:
        List of dicts with parameter value and resulting costs
    """
    results = []
    
    for value in param_range:
        # Create modified cost model
        model_dict = cost_model.__dict__.copy()
        model_dict[param_name] = value
        modified_model = CostModel(**model_dict)
        
        results.append({
            param_name: value,
            'planned_cost': modified_model.total_planned_maintenance_cost(),
            'unplanned_cost': modified_model.total_unplanned_maintenance_cost(),
            'cost_avoidance': modified_model.cost_avoidance()
        })
    
    return results
