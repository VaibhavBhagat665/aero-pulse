"""
CMMS (Computerized Maintenance Management System) integration.

Provides adapters for common CMMS platforms:
- SAP PM (Plant Maintenance)
- IBM Maximo
- Oracle EAM
- Generic REST API adapter

Supports:
- Work order creation and tracking
- Asset registry synchronization
- Maintenance history retrieval
- Spare parts inventory checks
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any
from datetime import datetime
from abc import ABC, abstractmethod
import json
from pathlib import Path
import requests


@dataclass
class Asset:
    """Asset representation compatible with ISO 14224."""
    asset_id: str
    asset_type: str  # 'turbofan', 'compressor', etc.
    serial_number: str
    installation_date: datetime
    location: str
    criticality: str  # 'high', 'medium', 'low'
    metadata: Dict[str, Any] = None
    
    def to_dict(self) -> Dict:
        d = asdict(self)
        d['installation_date'] = self.installation_date.isoformat()
        return d


@dataclass
class MaintenanceRecord:
    """Historical maintenance event."""
    record_id: str
    asset_id: str
    event_date: datetime
    event_type: str  # 'inspection', 'repair', 'replacement', 'failure'
    description: str
    cost: float
    downtime_hours: float
    parts_used: List[str]
    technician: str
    completion_status: str  # 'completed', 'pending', 'cancelled'
    
    def to_dict(self) -> Dict:
        d = asdict(self)
        d['event_date'] = self.event_date.isoformat()
        return d


class CMMSAdapter(ABC):
    """Base adapter interface for CMMS systems."""
    
    @abstractmethod
    def create_work_order(self, work_order: Dict) -> str:
        """
        Create work order in CMMS.
        
        Args:
            work_order: Work order dict from workorder.py
            
        Returns:
            CMMS work order ID
        """
        pass
    
    @abstractmethod
    def get_asset_info(self, asset_id: str) -> Asset:
        """Retrieve asset information."""
        pass
    
    @abstractmethod
    def get_maintenance_history(self, asset_id: str, 
                                lookback_days: int = 365) -> List[MaintenanceRecord]:
        """Retrieve maintenance history for an asset."""
        pass
    
    @abstractmethod
    def check_spare_parts(self, part_ids: List[str]) -> Dict[str, int]:
        """
        Check spare parts availability.
        
        Returns:
            Dict mapping part IDs to available quantities
        """
        pass
    
    @abstractmethod
    def update_work_order_status(self, wo_id: str, status: str, notes: str = None):
        """Update work order status."""
        pass


class RESTCMSAdapter(CMMSAdapter):
    """
    Generic REST API adapter.
    
    Assumes JSON-based REST API with standard CRUD operations.
    Configure endpoints and authentication via config dict.
    """
    
    def __init__(self, base_url: str, auth_token: str = None,
                 api_key: str = None, timeout: int = 30):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        
        self.headers = {'Content-Type': 'application/json'}
        
        if auth_token:
            self.headers['Authorization'] = f'Bearer {auth_token}'
        elif api_key:
            self.headers['X-API-Key'] = api_key
    
    def _request(self, method: str, endpoint: str, 
                data: Dict = None, params: Dict = None) -> Dict:
        """Make HTTP request with error handling."""
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        
        try:
            response = requests.request(
                method=method,
                url=url,
                headers=self.headers,
                json=data,
                params=params,
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            raise CMSCommunicationError(f"CMMS API error: {e}")
    
    def create_work_order(self, work_order: Dict) -> str:
        """Create work order via POST /work-orders."""
        response = self._request('POST', '/work-orders', data=work_order)
        return response.get('work_order_id') or response.get('id')
    
    def get_asset_info(self, asset_id: str) -> Asset:
        """GET /assets/{asset_id}."""
        data = self._request('GET', f'/assets/{asset_id}')
        
        return Asset(
            asset_id=data['asset_id'],
            asset_type=data.get('asset_type', 'unknown'),
            serial_number=data.get('serial_number', ''),
            installation_date=datetime.fromisoformat(data['installation_date']),
            location=data.get('location', ''),
            criticality=data.get('criticality', 'medium'),
            metadata=data.get('metadata', {})
        )
    
    def get_maintenance_history(self, asset_id: str, 
                                lookback_days: int = 365) -> List[MaintenanceRecord]:
        """GET /assets/{asset_id}/maintenance-history."""
        params = {'lookback_days': lookback_days}
        data = self._request('GET', f'/assets/{asset_id}/maintenance-history', params=params)
        
        records = []
        for item in data.get('records', []):
            records.append(MaintenanceRecord(
                record_id=item['record_id'],
                asset_id=asset_id,
                event_date=datetime.fromisoformat(item['event_date']),
                event_type=item['event_type'],
                description=item['description'],
                cost=item.get('cost', 0.0),
                downtime_hours=item.get('downtime_hours', 0.0),
                parts_used=item.get('parts_used', []),
                technician=item.get('technician', ''),
                completion_status=item.get('completion_status', 'completed')
            ))
        
        return records
    
    def check_spare_parts(self, part_ids: List[str]) -> Dict[str, int]:
        """POST /inventory/check."""
        data = {'part_ids': part_ids}
        response = self._request('POST', '/inventory/check', data=data)
        return response.get('availability', {})
    
    def update_work_order_status(self, wo_id: str, status: str, notes: str = None):
        """PATCH /work-orders/{wo_id}."""
        data = {'status': status}
        if notes:
            data['notes'] = notes
        self._request('PATCH', f'/work-orders/{wo_id}', data=data)


class MockCMSAdapter(CMMSAdapter):
    """
    Mock adapter for testing and demos.
    
    Stores data in-memory without external dependencies.
    """
    
    def __init__(self):
        self.work_orders = {}
        self.assets = {}
        self.maintenance_history = {}
        self.spare_parts = {}
        self._next_wo_id = 1
    
    def create_work_order(self, work_order: Dict) -> str:
        """Store work order in memory."""
        wo_id = f"WO-{self._next_wo_id:06d}"
        self._next_wo_id += 1
        
        self.work_orders[wo_id] = {
            **work_order,
            'created_at': datetime.now().isoformat(),
            'status': 'pending'
        }
        
        return wo_id
    
    def get_asset_info(self, asset_id: str) -> Asset:
        """Return mock asset or create placeholder."""
        if asset_id not in self.assets:
            self.assets[asset_id] = Asset(
                asset_id=asset_id,
                asset_type='turbofan',
                serial_number=f'SN-{asset_id}',
                installation_date=datetime(2020, 1, 1),
                location='Test Facility',
                criticality='high'
            )
        
        return self.assets[asset_id]
    
    def get_maintenance_history(self, asset_id: str, 
                                lookback_days: int = 365) -> List[MaintenanceRecord]:
        """Return stored history or empty list."""
        return self.maintenance_history.get(asset_id, [])
    
    def check_spare_parts(self, part_ids: List[str]) -> Dict[str, int]:
        """Return mock availability (always in stock for demo)."""
        return {part_id: 10 for part_id in part_ids}
    
    def update_work_order_status(self, wo_id: str, status: str, notes: str = None):
        """Update work order in memory."""
        if wo_id in self.work_orders:
            self.work_orders[wo_id]['status'] = status
            if notes:
                self.work_orders[wo_id].setdefault('notes', []).append({
                    'timestamp': datetime.now().isoformat(),
                    'note': notes
                })
    
    def get_work_order(self, wo_id: str) -> Optional[Dict]:
        """Retrieve work order for inspection."""
        return self.work_orders.get(wo_id)
    
    def save_to_file(self, path: Path):
        """Persist mock data to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'work_orders': self.work_orders,
            'assets': {k: v.to_dict() for k, v in self.assets.items()},
            'spare_parts': self.spare_parts
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)


class SAPPMAdapter(CMMSAdapter):
    """
    Adapter for SAP Plant Maintenance (PM).
    
    Requires SAP NetWeaver RFC SDK or REST API access.
    This is a skeleton - full implementation needs SAP credentials.
    """
    
    def __init__(self, sap_config: Dict):
        """
        Args:
            sap_config: Dict with connection params
                - host, sysnr, client, user, passwd
                OR
                - api_url, api_key
        """
        self.config = sap_config
        # TODO: Initialize SAP connection (pyrfc or REST)
        raise NotImplementedError("SAP PM adapter requires SAP SDK configuration")
    
    def create_work_order(self, work_order: Dict) -> str:
        # Map to SAP IW31 transaction fields
        # Create notification or order via BAPI
        raise NotImplementedError()
    
    def get_asset_info(self, asset_id: str) -> Asset:
        # Query equipment master (IK01)
        raise NotImplementedError()
    
    def get_maintenance_history(self, asset_id: str, 
                                lookback_days: int = 365) -> List[MaintenanceRecord]:
        # Query order history (IW39)
        raise NotImplementedError()
    
    def check_spare_parts(self, part_ids: List[str]) -> Dict[str, int]:
        # Query MM inventory (MB52)
        raise NotImplementedError()
    
    def update_work_order_status(self, wo_id: str, status: str, notes: str = None):
        # Update order via BAPI or IW32
        raise NotImplementedError()


class CMSCommunicationError(Exception):
    """Raised when CMMS communication fails."""
    pass


def create_cmms_adapter(adapter_type: str, config: Dict = None) -> CMMSAdapter:
    """
    Factory function for CMMS adapters.
    
    Args:
        adapter_type: 'rest', 'mock', 'sap', 'maximo', 'oracle'
        config: Adapter-specific configuration
        
    Returns:
        Configured CMMSAdapter instance
    """
    config = config or {}
    
    if adapter_type == 'mock':
        return MockCMSAdapter()
    
    elif adapter_type == 'rest':
        return RESTCMSAdapter(
            base_url=config['base_url'],
            auth_token=config.get('auth_token'),
            api_key=config.get('api_key'),
            timeout=config.get('timeout', 30)
        )
    
    elif adapter_type == 'sap':
        return SAPPMAdapter(config)
    
    else:
        raise ValueError(f"Unknown adapter type: {adapter_type}. "
                        f"Choose from: rest, mock, sap")


def enrich_work_order_with_cmms(work_order: Dict, cmms: CMMSAdapter) -> Dict:
    """
    Enrich work order with CMMS data.
    
    Adds:
    - Asset details
    - Maintenance history
    - Spare parts availability
    
    Args:
        work_order: Base work order from workorder.py
        cmms: CMMS adapter instance
        
    Returns:
        Enriched work order dict
    """
    asset_id = work_order.get('asset_id') or work_order.get('unit_id')
    
    if not asset_id:
        return work_order
    
    # Fetch asset info
    try:
        asset = cmms.get_asset_info(asset_id)
        work_order['asset_details'] = asset.to_dict()
    except Exception as e:
        work_order['asset_details'] = {'error': str(e)}
    
    # Fetch recent maintenance
    try:
        history = cmms.get_maintenance_history(asset_id, lookback_days=90)
        work_order['recent_maintenance'] = [h.to_dict() for h in history[-5:]]
        work_order['mtbf_days'] = _estimate_mtbf(history)
    except Exception as e:
        work_order['recent_maintenance'] = []
        work_order['mtbf_days'] = None
    
    # Check spare parts
    required_parts = work_order.get('required_parts', [])
    if required_parts:
        try:
            availability = cmms.check_spare_parts(required_parts)
            work_order['parts_availability'] = availability
            work_order['all_parts_available'] = all(
                availability.get(p, 0) > 0 for p in required_parts
            )
        except Exception as e:
            work_order['parts_availability'] = {}
            work_order['all_parts_available'] = None
    
    return work_order


def _estimate_mtbf(history: List[MaintenanceRecord]) -> Optional[float]:
    """Estimate Mean Time Between Failures from history."""
    failures = [h for h in history if h.event_type == 'failure']
    
    if len(failures) < 2:
        return None
    
    failure_dates = sorted([f.event_date for f in failures])
    intervals = [(failure_dates[i+1] - failure_dates[i]).days 
                for i in range(len(failure_dates) - 1)]
    
    return sum(intervals) / len(intervals) if intervals else None
