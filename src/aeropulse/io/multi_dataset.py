"""
Multi-dataset handling for C-MAPSS FD001-FD004.

Provides unified interface for all four NASA turbofan datasets:
- FD001: Single operating condition, single fault mode
- FD002: Multiple operating conditions, single fault mode
- FD003: Single operating condition, multiple fault modes
- FD004: Multiple operating conditions, multiple fault modes
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, List
from dataclasses import dataclass

from aeropulse.io.loaders import load_cmapss_train, load_cmapss_test
from aeropulse.features.engineer import FeatureEngineer
from aeropulse.features.regime import detect_regime


@dataclass
class DatasetConfig:
    """Configuration for a C-MAPSS dataset variant."""
    name: str
    n_conditions: int  # Number of operating conditions
    n_fault_modes: int  # Number of fault modes
    has_regime_variation: bool
    regime_method: str  # 'kmeans', 'thresholds', or 'supervised'
    expected_train_units: int
    expected_test_units: int


# Dataset specifications from NASA documentation
DATASET_CONFIGS = {
    'FD001': DatasetConfig(
        name='FD001',
        n_conditions=1,
        n_fault_modes=1,
        has_regime_variation=False,
        regime_method='thresholds',  # Simple thresholding for single condition
        expected_train_units=100,
        expected_test_units=100
    ),
    'FD002': DatasetConfig(
        name='FD002',
        n_conditions=6,
        n_fault_modes=1,
        has_regime_variation=True,
        regime_method='kmeans',  # Clustering for multiple conditions
        expected_train_units=260,
        expected_test_units=259
    ),
    'FD003': DatasetConfig(
        name='FD003',
        n_conditions=1,
        n_fault_modes=2,
        has_regime_variation=False,
        regime_method='thresholds',
        expected_train_units=100,
        expected_test_units=100
    ),
    'FD004': DatasetConfig(
        name='FD004',
        n_conditions=6,
        n_fault_modes=2,
        has_regime_variation=True,
        regime_method='kmeans',
        expected_train_units=249,
        expected_test_units=248
    ),
}


class MultiDatasetLoader:
    """
    Unified loader for all C-MAPSS datasets.
    
    Handles:
    - Loading train/test splits
    - Regime detection adapted to dataset characteristics
    - Feature engineering
    - Consistent preprocessing
    """
    
    def __init__(self, data_dir: Path, feature_config: Dict = None):
        """
        Args:
            data_dir: Root directory containing CMAPSSData folder
            feature_config: Configuration for feature engineering
        """
        self.data_dir = Path(data_dir)
        self.feature_config = feature_config or {}
        self.configs = DATASET_CONFIGS
        
    def load_dataset(self, dataset_name: str, 
                    max_rul: int = 125,
                    with_features: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load a specific dataset with consistent preprocessing.
        
        Args:
            dataset_name: 'FD001', 'FD002', 'FD003', or 'FD004'
            max_rul: RUL clipping threshold
            with_features: Whether to engineer features
            
        Returns:
            (train_df, test_df) with consistent schema
        """
        if dataset_name not in self.configs:
            raise ValueError(f"Unknown dataset: {dataset_name}. "
                           f"Choose from {list(self.configs.keys())}")
        
        config = self.configs[dataset_name]
        
        print(f"Loading {dataset_name}...")
        print(f"  Conditions: {config.n_conditions}, Fault modes: {config.n_fault_modes}")
        
        # Load raw data
        train_df = load_cmapss_train(self.data_dir, dataset_name)
        test_df = load_cmapss_test(self.data_dir, dataset_name)
        
        # Validate unit counts
        train_units = train_df['unit_id'].nunique()
        test_units = test_df['unit_id'].nunique()
        
        print(f"  Train units: {train_units} (expected {config.expected_train_units})")
        print(f"  Test units: {test_units} (expected {config.expected_test_units})")
        
        # Clip RUL
        train_df['RUL'] = train_df['RUL'].clip(upper=max_rul)
        test_df['RUL'] = test_df['RUL'].clip(upper=max_rul)
        
        # Regime detection
        train_df = self._add_regime_labels(train_df, config)
        test_df = self._add_regime_labels(test_df, config)
        
        # Feature engineering
        if with_features:
            engineer = FeatureEngineer(**self.feature_config)
            train_df = engineer.fit_transform(train_df)
            test_df = engineer.transform(test_df)
        
        return train_df, test_df
    
    def _add_regime_labels(self, df: pd.DataFrame, config: DatasetConfig) -> pd.DataFrame:
        """Add regime labels based on dataset characteristics."""
        
        if not config.has_regime_variation:
            # Single condition: simple regime detection
            df = detect_regime(
                df,
                n_regimes=3,
                method='thresholds',
                sensors=['T24', 'T50', 'P30']
            )
        else:
            # Multiple conditions: clustering-based
            df = detect_regime(
                df,
                n_regimes=config.n_conditions,
                method='kmeans',
                sensors=['altitude', 'mach', 'TRA']  # Operating condition proxies
            )
        
        return df
    
    def load_all_datasets(self, max_rul: int = 125,
                         with_features: bool = True) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Load all four datasets.
        
        Returns:
            Dict mapping dataset names to (train_df, test_df) tuples
        """
        datasets = {}
        
        for dataset_name in self.configs.keys():
            try:
                train_df, test_df = self.load_dataset(
                    dataset_name, max_rul, with_features
                )
                datasets[dataset_name] = (train_df, test_df)
            except Exception as e:
                print(f"Failed to load {dataset_name}: {e}")
        
        return datasets
    
    def get_cross_dataset_stats(self) -> pd.DataFrame:
        """
        Compare statistics across all datasets.
        
        Returns:
            DataFrame with per-dataset statistics
        """
        stats = []
        
        datasets = self.load_all_datasets(with_features=False)
        
        for name, (train_df, test_df) in datasets.items():
            config = self.configs[name]
            
            stat = {
                'dataset': name,
                'n_conditions': config.n_conditions,
                'n_fault_modes': config.n_fault_modes,
                'train_units': train_df['unit_id'].nunique(),
                'test_units': test_df['unit_id'].nunique(),
                'train_cycles': len(train_df),
                'test_cycles': len(test_df),
                'avg_train_life': train_df.groupby('unit_id')['cycle'].max().mean(),
                'avg_test_life': test_df.groupby('unit_id')['cycle'].max().mean(),
                'train_rul_mean': train_df['RUL'].mean(),
                'test_rul_mean': test_df['RUL'].mean(),
            }
            
            stats.append(stat)
        
        return pd.DataFrame(stats)


class CrossDatasetEvaluator:
    """
    Evaluate model performance across multiple datasets.
    
    Useful for assessing generalization and transfer learning.
    """
    
    def __init__(self, loader: MultiDatasetLoader):
        self.loader = loader
        
    def train_on_one_test_on_all(self, model, train_dataset: str,
                                 test_datasets: List[str] = None) -> Dict[str, Dict[str, float]]:
        """
        Train on one dataset, test on all others.
        
        Measures domain transfer capability.
        
        Args:
            model: sklearn-compatible model
            train_dataset: Dataset to train on
            test_datasets: Datasets to test on (default: all others)
            
        Returns:
            Dict mapping dataset names to metrics
        """
        from aeropulse.models.evaluate import compute_metrics
        
        if test_datasets is None:
            test_datasets = [d for d in self.loader.configs.keys() if d != train_dataset]
        
        # Load training data
        train_df, _ = self.loader.load_dataset(train_dataset)
        
        # Separate features and target
        feature_cols = [c for c in train_df.columns 
                       if c not in ['unit_id', 'cycle', 'RUL', 'regime']]
        
        X_train = train_df[feature_cols].values
        y_train = train_df['RUL'].values
        
        # Train model
        print(f"Training on {train_dataset}...")
        model.fit(X_train, y_train)
        
        # Test on all datasets
        results = {}
        
        for test_dataset in test_datasets:
            print(f"Testing on {test_dataset}...")
            _, test_df = self.loader.load_dataset(test_dataset)
            
            X_test = test_df[feature_cols].values
            y_test = test_df['RUL'].values
            
            y_pred = model.predict(X_test)
            
            metrics = compute_metrics(y_test, y_pred)
            results[test_dataset] = metrics
        
        return results
    
    def ensemble_across_datasets(self, models: Dict[str, any], 
                                test_dataset: str) -> np.ndarray:
        """
        Create ensemble by training models on different datasets.
        
        Args:
            models: Dict mapping dataset names to models
            test_dataset: Dataset to predict on
            
        Returns:
            Ensemble predictions
        """
        _, test_df = self.loader.load_dataset(test_dataset)
        
        feature_cols = [c for c in test_df.columns 
                       if c not in ['unit_id', 'cycle', 'RUL', 'regime']]
        X_test = test_df[feature_cols].values
        
        predictions = []
        
        for train_dataset, model in models.items():
            if train_dataset == test_dataset:
                continue
            
            train_df, _ = self.loader.load_dataset(train_dataset)
            X_train = train_df[feature_cols].values
            y_train = train_df['RUL'].values
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            predictions.append(y_pred)
        
        # Average predictions
        ensemble_pred = np.mean(predictions, axis=0)
        
        return ensemble_pred


def get_dataset_difficulty_ranking() -> List[str]:
    """
    Return datasets ordered by difficulty (empirical).
    
    Based on NASA challenge results:
    FD001 < FD003 < FD002 < FD004
    """
    return ['FD001', 'FD003', 'FD002', 'FD004']


def suggest_training_strategy(dataset_name: str) -> Dict[str, any]:
    """
    Suggest hyperparameters and strategies based on dataset.
    
    Returns:
        Dict with recommendations
    """
    config = DATASET_CONFIGS[dataset_name]
    
    strategy = {
        'dataset': dataset_name,
        'difficulty': 'easy' if config.n_conditions == 1 else 'hard',
        'recommended_cv_folds': 5 if config.n_conditions == 1 else 3,
        'recommended_max_rul': 125,
        'regime_aware_modeling': config.has_regime_variation,
        'stratify_by_regime': config.has_regime_variation,
    }
    
    # Model-specific recommendations
    if config.n_conditions > 1:
        strategy['model_suggestions'] = [
            'Use Mondrian conformal prediction stratified by regime',
            'Consider regime-specific models or ensemble',
            'Increase model capacity (deeper LSTM, more LGBM trees)',
        ]
    else:
        strategy['model_suggestions'] = [
            'Standard conformal prediction sufficient',
            'Simpler models may generalize better',
        ]
    
    return strategy
