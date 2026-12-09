"""
Maintenance scheduling optimizer.

Provides:
- Multi-asset scheduling
- Resource constraint handling
- Calendar optimization
- Crew allocation
- Spare parts coordination
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from datetime import datetime, timedelta
from enum import Enum
import heapq


class TaskPriority(Enum):
    """Priority levels for maintenance tasks."""
    CRITICAL = 1  # Imminent failure
    HIGH = 2      # Near threshold
    MEDIUM = 3    # Approaching threshold
    LOW = 4       # Routine


@dataclass
class MaintenanceTask:
    """A maintenance task to be scheduled."""
    task_id: str
    asset_id: str
    task_type: str  # 'inspection', 'repair', 'replacement'
    
    # Timing
    earliest_start: datetime
    latest_completion: datetime  # Deadline
    estimated_duration_hours: float
    
    # Resources
    required_crew_size: int
    required_skills: Set[str]
    required_parts: List[str]
    
    # Priority
    priority: TaskPriority
    rul: Optional[float] = None
    cost_if_delayed: float = 0.0
    
    # State
    scheduled_start: Optional[datetime] = None
    assigned_crew: Optional[List[str]] = None
    status: str = 'pending'  # 'pending', 'scheduled', 'in_progress', 'completed'
    
    def __lt__(self, other):
        """For priority queue ordering."""
        return self.priority.value < other.priority.value


@dataclass
class CrewMember:
    """Maintenance crew member."""
    crew_id: str
    name: str
    skills: Set[str]
    availability: List[tuple]  # List of (start, end) datetime tuples
    max_hours_per_week: float = 40.0
    hourly_cost: float = 50.0
    
    def is_available(self, start: datetime, duration_hours: float) -> bool:
        """Check if crew member is available for a task."""
        end = start + timedelta(hours=duration_hours)
        
        for avail_start, avail_end in self.availability:
            if start >= avail_start and end <= avail_end:
                return True
        
        return False
    
    def has_skills(self, required_skills: Set[str]) -> bool:
        """Check if crew member has required skills."""
        return required_skills.issubset(self.skills)


@dataclass
class SchedulingConstraints:
    """Constraints for scheduling optimization."""
    
    # Resource constraints
    max_concurrent_tasks: int = 3
    min_time_between_tasks_hours: float = 1.0
    
    # Crew constraints
    max_overtime_hours_per_week: float = 10.0
    min_rest_hours_between_shifts: float = 8.0
    
    # Facility constraints
    maintenance_facility_capacity: int = 2  # Max assets in bay simultaneously
    
    # Operational constraints
    blackout_periods: List[tuple] = field(default_factory=list)  # No maintenance windows
    preferred_maintenance_windows: List[tuple] = field(default_factory=list)
    
    # Cost constraints
    overtime_cost_multiplier: float = 1.5
    weekend_cost_multiplier: float = 1.3


class MaintenanceScheduler:
    """
    Optimize maintenance scheduling across multiple assets.
    
    Uses priority-based greedy scheduling with constraint checking.
    """
    
    def __init__(self, constraints: SchedulingConstraints,
                 crew: List[CrewMember],
                 planning_horizon_days: int = 90):
        self.constraints = constraints
        self.crew = crew
        self.planning_horizon = planning_horizon_days
        
        self.scheduled_tasks: List[MaintenanceTask] = []
        self.task_queue: List[MaintenanceTask] = []
        
    def add_task(self, task: MaintenanceTask):
        """Add task to scheduling queue."""
        heapq.heappush(self.task_queue, task)
    
    def add_tasks(self, tasks: List[MaintenanceTask]):
        """Add multiple tasks."""
        for task in tasks:
            self.add_task(task)
    
    def schedule(self, start_date: datetime = None) -> List[MaintenanceTask]:
        """
        Generate optimized schedule.
        
        Args:
            start_date: Start of planning horizon
            
        Returns:
            List of scheduled tasks
        """
        if start_date is None:
            start_date = datetime.now()
        
        end_date = start_date + timedelta(days=self.planning_horizon)
        
        scheduled = []
        
        # Process tasks by priority
        while self.task_queue:
            task = heapq.heappop(self.task_queue)
            
            # Find earliest feasible start time
            candidate_start = max(task.earliest_start, start_date)
            
            while candidate_start <= task.latest_completion:
                # Check all constraints
                if self._is_feasible(task, candidate_start):
                    # Schedule task
                    task.scheduled_start = candidate_start
                    task.status = 'scheduled'
                    
                    # Assign crew
                    task.assigned_crew = self._assign_crew(task, candidate_start)
                    
                    scheduled.append(task)
                    self.scheduled_tasks.append(task)
                    break
                
                # Try next time slot (1 hour increment)
                candidate_start += timedelta(hours=1)
            
            if task.status != 'scheduled':
                # Could not schedule - log warning
                print(f"Warning: Could not schedule task {task.task_id} "
                      f"within deadline {task.latest_completion}")
        
        # Sort by scheduled start time
        scheduled.sort(key=lambda t: t.scheduled_start)
        
        return scheduled
    
    def _is_feasible(self, task: MaintenanceTask, start_time: datetime) -> bool:
        """Check if scheduling task at start_time is feasible."""
        
        # Check blackout periods
        end_time = start_time + timedelta(hours=task.estimated_duration_hours)
        
        for blackout_start, blackout_end in self.constraints.blackout_periods:
            if not (end_time <= blackout_start or start_time >= blackout_end):
                return False
        
        # Check concurrent tasks limit
        concurrent = self._count_concurrent_tasks(start_time, end_time)
        if concurrent >= self.constraints.max_concurrent_tasks:
            return False
        
        # Check facility capacity
        facility_load = self._count_facility_load(start_time, end_time)
        if facility_load >= self.constraints.maintenance_facility_capacity:
            return False
        
        # Check crew availability
        available_crew = self._find_available_crew(task, start_time)
        if len(available_crew) < task.required_crew_size:
            return False
        
        return True
    
    def _count_concurrent_tasks(self, start: datetime, end: datetime) -> int:
        """Count tasks running during time window."""
        count = 0
        
        for scheduled_task in self.scheduled_tasks:
            if scheduled_task.scheduled_start is None:
                continue
            
            task_start = scheduled_task.scheduled_start
            task_end = task_start + timedelta(hours=scheduled_task.estimated_duration_hours)
            
            # Check overlap
            if not (end <= task_start or start >= task_end):
                count += 1
        
        return count
    
    def _count_facility_load(self, start: datetime, end: datetime) -> int:
        """Count assets in maintenance facility during time window."""
        assets_in_facility = set()
        
        for scheduled_task in self.scheduled_tasks:
            if scheduled_task.scheduled_start is None:
                continue
            
            task_start = scheduled_task.scheduled_start
            task_end = task_start + timedelta(hours=scheduled_task.estimated_duration_hours)
            
            if not (end <= task_start or start >= task_end):
                assets_in_facility.add(scheduled_task.asset_id)
        
        return len(assets_in_facility)
    
    def _find_available_crew(self, task: MaintenanceTask, 
                            start_time: datetime) -> List[CrewMember]:
        """Find crew members available and qualified for task."""
        available = []
        
        for crew_member in self.crew:
            if (crew_member.has_skills(task.required_skills) and
                crew_member.is_available(start_time, task.estimated_duration_hours)):
                available.append(crew_member)
        
        return available
    
    def _assign_crew(self, task: MaintenanceTask, 
                    start_time: datetime) -> List[str]:
        """Assign crew members to task."""
        available = self._find_available_crew(task, start_time)
        
        # Simple strategy: assign first N available crew
        assigned = available[:task.required_crew_size]
        
        # Update crew availability (remove assigned time slot)
        end_time = start_time + timedelta(hours=task.estimated_duration_hours)
        
        for crew_member in assigned:
            # Mark time as unavailable (simplified - full impl would split availability)
            new_availability = []
            for avail_start, avail_end in crew_member.availability:
                if end_time <= avail_start or start_time >= avail_end:
                    # No overlap - keep as is
                    new_availability.append((avail_start, avail_end))
                else:
                    # Overlap - split availability
                    if avail_start < start_time:
                        new_availability.append((avail_start, start_time))
                    if end_time < avail_end:
                        new_availability.append((end_time, avail_end))
            
            crew_member.availability = new_availability
        
        return [c.crew_id for c in assigned]
    
    def calculate_schedule_cost(self) -> Dict[str, float]:
        """Calculate total cost of current schedule."""
        total_labor_cost = 0.0
        total_downtime_hours = 0.0
        
        for task in self.scheduled_tasks:
            if task.scheduled_start is None:
                continue
            
            # Labor cost
            crew_cost = sum(
                next((c.hourly_cost for c in self.crew if c.crew_id == crew_id), 50.0)
                for crew_id in (task.assigned_crew or [])
            )
            
            labor_cost = crew_cost * task.estimated_duration_hours
            
            # Overtime/weekend multipliers
            if task.scheduled_start.weekday() >= 5:  # Weekend
                labor_cost *= self.constraints.weekend_cost_multiplier
            
            total_labor_cost += labor_cost
            total_downtime_hours += task.estimated_duration_hours
        
        return {
            'total_labor_cost': total_labor_cost,
            'total_downtime_hours': total_downtime_hours,
            'n_tasks_scheduled': len(self.scheduled_tasks),
            'avg_cost_per_task': total_labor_cost / len(self.scheduled_tasks) if self.scheduled_tasks else 0
        }
    
    def export_calendar(self, output_format: str = 'dict') -> List[Dict]:
        """
        Export schedule in calendar format.
        
        Args:
            output_format: 'dict', 'ical', or 'json'
            
        Returns:
            List of calendar events
        """
        events = []
        
        for task in self.scheduled_tasks:
            if task.scheduled_start is None:
                continue
            
            end_time = task.scheduled_start + timedelta(hours=task.estimated_duration_hours)
            
            event = {
                'title': f"{task.task_type.title()} - {task.asset_id}",
                'start': task.scheduled_start.isoformat(),
                'end': end_time.isoformat(),
                'task_id': task.task_id,
                'asset_id': task.asset_id,
                'priority': task.priority.name,
                'crew': task.assigned_crew,
                'location': 'Maintenance Facility'
            }
            
            events.append(event)
        
        return events
    
    def get_crew_utilization(self) -> Dict[str, Dict]:
        """Calculate utilization per crew member."""
        utilization = {}
        
        for crew_member in self.crew:
            assigned_tasks = [
                t for t in self.scheduled_tasks 
                if t.assigned_crew and crew_member.crew_id in t.assigned_crew
            ]
            
            total_hours = sum(t.estimated_duration_hours for t in assigned_tasks)
            
            utilization[crew_member.crew_id] = {
                'name': crew_member.name,
                'assigned_tasks': len(assigned_tasks),
                'total_hours': total_hours,
                'utilization_percent': (total_hours / (crew_member.max_hours_per_week * 
                                       (self.planning_horizon / 7))) * 100
            }
        
        return utilization
