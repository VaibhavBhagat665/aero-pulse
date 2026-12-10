"""
Model registry for version control and deployment.

Provides:
- Model versioning
- Artifact storage
- Metadata tracking
- Promotion workflows (staging → production)
"""

import pickle
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
from enum import Enum


class ModelStage(Enum):
    """Model lifecycle stage."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


@dataclass
class ModelVersion:
    """Model version metadata."""
    model_name: str
    version: str
    stage: ModelStage
    created_at: datetime
    artifact_path: str
    metrics: Dict[str, float]
    description: Optional[str] = None
    
    def to_dict(self) -> Dict:
        d = asdict(self)
        d['stage'] = self.stage.value
        d['created_at'] = self.created_at.isoformat()
        return d


class ModelRegistry:
    """Central registry for model management."""
    
    def __init__(self, registry_dir: Path):
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        
        self.models_dir = self.registry_dir / 'models'
        self.models_dir.mkdir(exist_ok=True)
        
        self.registry_file = self.registry_dir / 'registry.json'
        self._load_registry()
    
    def _load_registry(self):
        """Load registry from disk."""
        if self.registry_file.exists():
            with open(self.registry_file, 'r') as f:
                self.registry = json.load(f)
        else:
            self.registry = {}
    
    def _save_registry(self):
        """Save registry to disk."""
        with open(self.registry_file, 'w') as f:
            json.dump(self.registry, f, indent=2)
    
    def register_model(self, model_name: str, model, version: str,
                      metrics: Dict[str, float], stage: ModelStage = ModelStage.DEVELOPMENT,
                      description: str = None) -> ModelVersion:
        """Register a new model version."""
        
        # Create model directory
        model_dir = self.models_dir / model_name / version
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model artifact
        artifact_path = model_dir / 'model.pkl'
        with open(artifact_path, 'wb') as f:
            pickle.dump(model, f)
        
        # Create metadata
        model_version = ModelVersion(
            model_name=model_name,
            version=version,
            stage=stage,
            created_at=datetime.now(),
            artifact_path=str(artifact_path),
            metrics=metrics,
            description=description
        )
        
        # Save metadata
        metadata_path = model_dir / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(model_version.to_dict(), f, indent=2)
        
        # Update registry
        if model_name not in self.registry:
            self.registry[model_name] = []
        
        self.registry[model_name].append({
            'version': version,
            'stage': stage.value,
            'created_at': datetime.now().isoformat(),
            'metrics': metrics
        })
        
        self._save_registry()
        
        return model_version
    
    def promote_model(self, model_name: str, version: str, stage: ModelStage):
        """Promote model to a new stage."""
        model_dir = self.models_dir / model_name / version
        metadata_path = model_dir / 'metadata.json'
        
        if not metadata_path.exists():
            raise ValueError(f"Model {model_name} v{version} not found")
        
        # Update metadata
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        metadata['stage'] = stage.value
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Update registry
        for entry in self.registry[model_name]:
            if entry['version'] == version:
                entry['stage'] = stage.value
                break
        
        self._save_registry()
    
    def get_model(self, model_name: str, version: Optional[str] = None, stage: Optional[ModelStage] = None):
        """Load a model from registry."""
        
        if version:
            model_path = self.models_dir / model_name / version / 'model.pkl'
        elif stage:
            # Find version with given stage
            for entry in self.registry.get(model_name, []):
                if entry['stage'] == stage.value:
                    version = entry['version']
                    model_path = self.models_dir / model_name / version / 'model.pkl'
                    break
            else:
                raise ValueError(f"No {stage.value} model found for {model_name}")
        else:
            # Get latest version
            versions = self.registry.get(model_name, [])
            if not versions:
                raise ValueError(f"No models found for {model_name}")
            
            latest = max(versions, key=lambda x: x['created_at'])
            version = latest['version']
            model_path = self.models_dir / model_name / version / 'model.pkl'
        
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    
    def list_models(self) -> List[str]:
        """List all registered model names."""
        return list(self.registry.keys())
    
    def list_versions(self, model_name: str) -> List[Dict]:
        """List all versions of a model."""
        return self.registry.get(model_name, [])
