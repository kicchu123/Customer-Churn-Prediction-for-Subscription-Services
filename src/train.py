"""
Model training module with multiple algorithms and hyperparameter tuning.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
import logging
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

# Try to import XGBoost, fallback if not available
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not available. Install with: pip install xgboost")


class ModelTrainer:
    """
    Handles model training, hyperparameter tuning, and model evaluation.
    """
    
    def __init__(self, 
                 random_state: int = 42,
                 n_jobs: int = -1):
        """
        Initialize model trainer.
        
        Args:
            random_state: Random seed for reproducibility
            n_jobs: Number of parallel jobs (-1 for all cores)
        """
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.trained_models = {}
        self.best_model = None
        self.best_score = 0.0
        self.cv_results = {}
    
    def train_logistic_regression(self,
                                  X_train: np.ndarray,
                                  y_train: np.ndarray,
                                  **kwargs) -> LogisticRegression:
        """
        Train logistic regression model.
        
        Args:
            X_train: Training features
            y_train: Training target
            **kwargs: Additional parameters
            
        Returns:
            Trained model
        """
        params = {
            'C': 1.0,
            'max_iter': 1000,
            'solver': 'lbfgs',
            'random_state': self.random_state,
            'n_jobs': self.n_jobs
        }
        params.update(kwargs)
        
        model = LogisticRegression(**params)
        model.fit(X_train, y_train)
        
        logger.info("Logistic Regression model trained")
        return model
    
    def train_random_forest(self,
                           X_train: np.ndarray,
                           y_train: np.ndarray,
                           **kwargs) -> RandomForestClassifier:
        """
        Train random forest model.
        
        Args:
            X_train: Training features
            y_train: Training target
            **kwargs: Additional parameters
            
        Returns:
            Trained model
        """
        params = {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs
        }
        params.update(kwargs)
        
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        
        logger.info("Random Forest model trained")
        return model
    
    def train_xgboost(self,
                      X_train: np.ndarray,
                      y_train: np.ndarray,
                      **kwargs) -> 'XGBClassifier':
        """
        Train XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training target
            **kwargs: Additional parameters
            
        Returns:
            Trained model
        """
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost not installed. Install with: pip install xgboost")
        
        params = {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': self.random_state,
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'verbosity': 0
        }
        params.update(kwargs)
        
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        
        logger.info("XGBoost model trained")
        return model
    
    def hyperparameter_tuning(self,
                             X_train: np.ndarray,
                             y_train: np.ndarray,
                             model_type: str = 'random_forest',
                             method: str = 'randomized',
                             cv_folds: int = 5,
                             n_iter: int = 20) -> Tuple[Any, Dict]:
        """
        Perform hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
        
        Args:
            X_train: Training features
            y_train: Training target
            model_type: Type of model ('logistic_regression', 'random_forest', 'xgboost')
            method: 'grid' or 'randomized'
            cv_folds: Number of cross-validation folds
            n_iter: Number of iterations for randomized search
            
        Returns:
            Tuple of (best_model, best_params)
        """
        logger.info(f"Starting hyperparameter tuning for {model_type} using {method} search...")
        
        # Define parameter grids
        param_grids = {
            'logistic_regression': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'solver': ['lbfgs', 'liblinear'],
                'max_iter': [1000, 2000]
            },
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2']
            },
            'xgboost': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0]
            }
        }
        
        if model_type not in param_grids:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Get base estimator
        if model_type == 'logistic_regression':
            estimator = LogisticRegression(random_state=self.random_state, max_iter=2000)
        elif model_type == 'random_forest':
            estimator = RandomForestClassifier(random_state=self.random_state, n_jobs=self.n_jobs)
        elif model_type == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost not installed")
            estimator = XGBClassifier(random_state=self.random_state, use_label_encoder=False, eval_metric='logloss', verbosity=0)
        
        # Perform search
        if method == 'grid':
            search = GridSearchCV(
                estimator,
                param_grids[model_type],
                cv=cv_folds,
                scoring='roc_auc',
                n_jobs=self.n_jobs,
                verbose=1
            )
        elif method == 'randomized':
            search = RandomizedSearchCV(
                estimator,
                param_grids[model_type],
                n_iter=n_iter,
                cv=cv_folds,
                scoring='roc_auc',
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                verbose=1
            )
        else:
            raise ValueError(f"Unknown search method: {method}")
        
        search.fit(X_train, y_train)
        
        logger.info(f"Best parameters: {search.best_params_}")
        logger.info(f"Best CV score: {search.best_score_:.4f}")
        
        self.cv_results[model_type] = search.cv_results_
        
        return search.best_estimator_, search.best_params_
    
    def train_multiple_models(self,
                             X_train: np.ndarray,
                             y_train: np.ndarray,
                             models_to_train: list = None) -> Dict[str, Any]:
        """
        Train multiple models.
        
        Args:
            X_train: Training features
            y_train: Training target
            models_to_train: List of model types to train
            
        Returns:
            Dictionary of trained models
        """
        if models_to_train is None:
            models_to_train = ['logistic_regression', 'random_forest']
            if XGBOOST_AVAILABLE:
                models_to_train.append('xgboost')
        
        logger.info(f"Training models: {models_to_train}")
        
        for model_type in models_to_train:
            if model_type == 'logistic_regression':
                self.trained_models[model_type] = self.train_logistic_regression(X_train, y_train)
            elif model_type == 'random_forest':
                self.trained_models[model_type] = self.train_random_forest(X_train, y_train)
            elif model_type == 'xgboost':
                self.trained_models[model_type] = self.train_xgboost(X_train, y_train)
        
        return self.trained_models
    
    def evaluate_model(self,
                      model: Any,
                      X_test: np.ndarray,
                      y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model on test set.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary of evaluation metrics
        """
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
        else:
            metrics['roc_auc'] = 0.0
        
        return metrics
    
    def compare_models(self,
                      X_test: np.ndarray,
                      y_test: np.ndarray) -> pd.DataFrame:
        """
        Compare trained models on test set.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            DataFrame with model comparison
        """
        results = []
        
        for model_name, model in self.trained_models.items():
            metrics = self.evaluate_model(model, X_test, y_test)
            metrics['model'] = model_name
            results.append(metrics)
        
        df_results = pd.DataFrame(results)
        df_results = df_results.set_index('model')
        
        # Find best model by ROC-AUC
        best_model_name = df_results['roc_auc'].idxmax()
        self.best_model = self.trained_models[best_model_name]
        self.best_score = df_results.loc[best_model_name, 'roc_auc']
        
        logger.info(f"\nModel Comparison:\n{df_results}")
        logger.info(f"Best Model: {best_model_name} (ROC-AUC: {self.best_score:.4f})")
        
        return df_results
