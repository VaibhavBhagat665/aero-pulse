"""
Real-time inference engine for RUL prediction.

Provides:
- Model loading and caching
- Feature preprocessing pipeline
- Batch and streaming inference
- Multi-model ensemble
- Performance monitoring
"""

import pickle
import json
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
import numpy as np
import pandas as pd
from datetime import datetime
import logging
from dataclasses import dataclass, asdict

from aeropulse.features.engineer import FeatureEngineer
from aeropulse.features.regime import detect_regime
from aeropulse.models.conformal import MondrianCP
from aeropulse.triage.fsm import FSMAgent


logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Structured prediction output."""
    asset_id: str
    timestamp: datetime
    
    # Point prediction
    rul_predicted: float
    
    # Uncertainty
    rul_lower: Optional[float] = None
    rul_upper: Optional[float] = None
    confidence: Optional[float] = None
    
    # Regime and state
    regime: Optional[int] = None
    health_state: Optional[str] = None
    
    # Metadata
    model_version: str = "unknown"
    inference_time_ms: float = 0.0
    
    def to_dict(self) -> Dict:
        d = asdict(self)
        d['timestamp'] = self.timestamp.isoformat()
        return d


class ModelCache:
    """
    Lazy-loading model cache with TTL.
    
    Loads models on-demand and caches them in memory.
    """
    
    def __init__(self, model_dir: Path, max_cache_size: int = 5):
        self.model_dir = Path(model_dir)
        self.max_cache_size = max_cache_size
        self.cache: Dict[str, Any] = {}
        self.access_counts: Dict[str, int] = {}
    
    def load(self, model_name: str) -> Any:
        """Load model from cache or disk."""
        if model_name in self.cache:
            self.access_counts[model_name] += 1
            return self.cache[model_name]
        
        # Load from disk
        model_path = self.model_dir / f"{model_name}.pkl"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        logger.info(f"Loading model from {model_path}")
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        # Add to cache
        if len(self.cache) >= self.max_cache_size:
            # Evict least recently used
            lru_model = min(self.access_counts, key=self.access_counts.get)
            del self.cache[lru_model]
            del self.access_counts[lru_model]
            logger.info(f"Evicted model {lru_model} from cache")
        
        self.cache[model_name] = model
        self.access_counts[model_name] = 1
        
        return model
    
    def clear(self):
        """Clear all cached models."""
        self.cache.clear()
        self.access_counts.clear()


class InferenceEngine:
    """
    Production inference engine.
    
    Handles:
    - Model loading and caching
    - Feature preprocessing
    - Prediction with uncertainty
    - Health state assessment
    """
    
    def __init__(self, model_dir: Path, config: Dict = None):
        """
        Args:
            model_dir: Directory containing serialized models
            config: Configuration dict
        """
        self.model_dir = Path(model_dir)
        self.config = config or {}
        
        # Model cache
        self.model_cache = ModelCache(model_dir)
        
        # Feature engineer
        feature_config = self.config.get('features', {})
        self.feature_engineer = FeatureEngineer(**feature_config)
        
        # FSM agent
        fsm_config = self.config.get('fsm', {})
        self.fsm_agent = FSMAgent(**fsm_config)
        
        # Load metadata
        self._load_metadata()
    
    def _load_metadata(self):
        """Load model metadata (feature names, version, etc.)."""
        metadata_path = self.model_dir / 'metadata.json'
        
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {
                'model_version': 'unknown',
                'feature_names': [],
                'trained_on': None
            }
    
    def preprocess(self, raw_data: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess raw sensor data.
        
        Args:
            raw_data: DataFrame with raw sensor readings
            
        Returns:
            DataFrame with engineered features
        """
        # Regime detection
        df = detect_regime(
            raw_data,
            n_regimes=self.config.get('n_regimes', 3),
            method=self.config.get('regime_method', 'kmeans')
        )
        
        # Feature engineering
        df = self.feature_engineer.transform(df)
        
        return df
    
    def predict(self, data: pd.DataFrame, 
                model_name: str = 'ensemble',
                return_uncertainty: bool = True) -> List[PredictionResult]:
        """
        Predict RUL for input data.
        
        Args:
            data: Preprocessed feature data
            model_name: Name of model to use
            return_uncertainty: Include prediction intervals
            
        Returns:
            List of PredictionResult objects
        """
        start_time = datetime.now()
        
        # Load model
        model = self.model_cache.load(model_name)
        
        # Prepare features
        feature_cols = self.metadata.get('feature_names', [])
        
        if feature_cols:
            X = data[feature_cols].values
        else:
            # Use all numeric columns except metadata
            exclude_cols = ['unit_id', 'cycle', 'RUL', 'regime', 'timestamp']
            feature_cols = [c for c in data.columns if c not in exclude_cols]
            X = data[feature_cols].values
        
        # Predict
        y_pred = model.predict(X)
        
        # Uncertainty quantification
        lower, upper, confidence = None, None, None
        
        if return_uncertainty and hasattr(model, 'predict_with_uncertainty'):
            uncertainty = model.predict_with_uncertainty(X)
            lower = uncertainty.get('lower')
            upper = uncertainty.get('upper')
            
            if lower is not None and upper is not None:
                # Confidence as inverse of interval width
                width = upper - lower
                confidence = 1.0 / (1.0 + width / y_pred)
        
        # FSM health state
        regime = data['regime'].values if 'regime' in data.columns else None
        
        # Build results
        results = []
        
        for idx, row in data.iterrows():
            asset_id = row.get('unit_id', f'asset_{idx}')
            rul = y_pred[idx]
            
            # FSM state assessment
            health_state = self.fsm_agent.assess_state(
                rul=rul,
                regime=regime[idx] if regime is not None else 0
            )
            
            result = PredictionResult(
                asset_id=str(asset_id),
                timestamp=datetime.now(),
                rul_predicted=float(rul),
                rul_lower=float(lower[idx]) if lower is not None else None,
                rul_upper=float(upper[idx]) if upper is not None else None,
                confidence=float(confidence[idx]) if confidence is not None else None,
                regime=int(regime[idx]) if regime is not None else None,
                health_state=health_state.name if health_state else None,
                model_version=self.metadata.get('model_version', 'unknown'),
                inference_time_ms=(datetime.now() - start_time).total_seconds() * 1000
            )
            
            results.append(result)
        
        return results
    
    def predict_single(self, raw_data: pd.DataFrame, 
                      asset_id: str,
                      model_name: str = 'ensemble') -> PredictionResult:
        """
        Predict RUL for a single asset.
        
        Args:
            raw_data: Raw sensor data for one asset
            asset_id: Asset identifier
            model_name: Model to use
            
        Returns:
            Single PredictionResult
        """
        # Preprocess
        processed = self.preprocess(raw_data)
        
        # Predict
        results = self.predict(processed, model_name=model_name)
        
        # Return first result (should only be one)
        result = results[0]
        result.asset_id = asset_id
        
        return result
    
    def predict_batch(self, raw_data: pd.DataFrame,
                     model_name: str = 'ensemble',
                     batch_size: int = 1000) -> List[PredictionResult]:
        """
        Predict RUL for multiple assets in batches.
        
        Args:
            raw_data: Raw sensor data for multiple assets
            model_name: Model to use
            batch_size: Number of samples per batch
            
        Returns:
            List of PredictionResult objects
        """
        # Preprocess
        processed = self.preprocess(raw_data)
        
        all_results = []
        
        # Process in batches
        n_samples = len(processed)
        
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch = processed.iloc[start_idx:end_idx]
            
            results = self.predict(batch, model_name=model_name)
            all_results.extend(results)
            
            logger.info(f"Processed batch {start_idx}-{end_idx} / {n_samples}")
        
        return all_results
    
    def predict_stream(self, data_stream, model_name: str = 'ensemble'):
        """
        Generator for streaming predictions.
        
        Args:
            data_stream: Iterable of DataFrames (raw sensor data)
            model_name: Model to use
            
        Yields:
            PredictionResult objects
        """
        for raw_data in data_stream:
            # Preprocess
            processed = self.preprocess(raw_data)
            
            # Predict
            results = self.predict(processed, model_name=model_name)
            
            for result in results:
                yield result


class EnsembleInference:
    """
    Ensemble inference combining multiple models.
    
    Strategies:
    - Average: Simple mean
    - Weighted: Confidence-weighted mean
    - Voting: Median
    """
    
    def __init__(self, model_cache: ModelCache, 
                 model_names: List[str],
                 strategy: str = 'weighted'):
        """
        Args:
            model_cache: ModelCache instance
            model_names: List of model names to ensemble
            strategy: 'average', 'weighted', or 'voting'
        """
        self.model_cache = model_cache
        self.model_names = model_names
        self.strategy = strategy
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Ensemble prediction."""
        predictions = []
        weights = []
        
        for model_name in self.model_names:
            model = self.model_cache.load(model_name)
            y_pred = model.predict(X)
            predictions.append(y_pred)
            
            # Weight by model performance (if available)
            if hasattr(model, 'cv_score_'):
                # Higher score = lower weight (assuming score is error metric)
                weights.append(1.0 / (1.0 + model.cv_score_))
            else:
                weights.append(1.0)
        
        predictions = np.array(predictions)
        weights = np.array(weights)
        weights = weights / weights.sum()  # Normalize
        
        if self.strategy == 'average':
            return np.mean(predictions, axis=0)
        elif self.strategy == 'weighted':
            return np.average(predictions, axis=0, weights=weights)
        elif self.strategy == 'voting':
            return np.median(predictions, axis=0)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")


def load_inference_engine(model_dir: Path, config_path: Optional[Path] = None) -> InferenceEngine:
    """
    Factory function to create inference engine.
    
    Args:
        model_dir: Directory with trained models
        config_path: Optional path to config JSON
        
    Returns:
        Configured InferenceEngine
    """
    config = {}
    
    if config_path and config_path.exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
    
    return InferenceEngine(model_dir, config)
