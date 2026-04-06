"""
Model evaluation module with visualization and metrics.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.model_selection import cross_val_score

logger = logging.getLogger(__name__)

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 5)


class ModelEvaluator:
    """
    Handles model evaluation and visualization.
    """
    
    def __init__(self, model: Any, model_name: str = "Model"):
        """
        Initialize evaluator.
        
        Args:
            model: Trained model
            model_name: Name of the model
        """
        self.model = model
        self.model_name = model_name
        self.metrics = {}
        self.cm = None
        self.fpr = None
        self.tpr = None
        self.roc_auc = None
    
    def calculate_metrics(self,
                         X_test: np.ndarray,
                         y_test: np.ndarray,
                         threshold: float = 0.5) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            X_test: Test features
            y_test: Test target
            threshold: Classification threshold
            
        Returns:
            Dictionary of metrics
        """
        # Get predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1] if hasattr(self.model, 'predict_proba') else y_pred
        
        # Apply custom threshold
        y_pred_threshold = (y_pred_proba >= threshold).astype(int)
        
        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred_threshold),
            'precision': precision_score(y_test, y_pred_threshold, zero_division=0),
            'recall': recall_score(y_test, y_pred_threshold, zero_division=0),
            'f1': f1_score(y_test, y_pred_threshold, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
        }
        
        # Calculate ROC curve
        self.fpr, self.tpr, _ = roc_curve(y_test, y_pred_proba)
        self.roc_auc = auc(self.fpr, self.tpr)
        
        # Calculate confusion matrix
        self.cm = confusion_matrix(y_test, y_pred_threshold)
        
        logger.info(f"\n{self.model_name} Evaluation Metrics:")
        for metric_name, value in self.metrics.items():
            logger.info(f"  {metric_name}: {value:.4f}")
        
        return self.metrics
    
    def print_classification_report(self,
                                    X_test: np.ndarray,
                                    y_test: np.ndarray) -> str:
        """
        Print detailed classification report.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            Report string
        """
        y_pred = self.model.predict(X_test)
        report = classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])
        logger.info(f"\nClassification Report:\n{report}")
        return report
    
    def plot_confusion_matrix(self,
                             X_test: np.ndarray,
                             y_test: np.ndarray,
                             save_path: str = None) -> None:
        """
        Plot confusion matrix.
        
        Args:
            X_test: Test features
            y_test: Test target
            save_path: Path to save the plot
        """
        y_pred = self.model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Churn', 'Churn'])
        disp.plot(ax=ax, cmap='Blues', values_format='d')
        plt.title(f'Confusion Matrix - {self.model_name}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, save_path: str = None) -> None:
        """
        Plot ROC curve.
        
        Args:
            save_path: Path to save the plot
        """
        if self.fpr is None or self.tpr is None:
            raise ValueError("ROC curve not calculated. Call calculate_metrics first.")
        
        plt.figure(figsize=(10, 8))
        plt.plot(self.fpr, self.tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {self.roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {self.model_name}')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        
        plt.show()
    
    def plot_precision_recall_curve(self,
                                    X_test: np.ndarray,
                                    y_test: np.ndarray,
                                    save_path: str = None) -> None:
        """
        Plot precision-recall curve.
        
        Args:
            X_test: Test features
            y_test: Test target
            save_path: Path to save the plot
        """
        y_pred_proba = self.model.predict_proba(X_test)[:, 1] if hasattr(self.model, 'predict_proba') else self.model.predict(X_test)
        
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='darkblue', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {self.model_name}')
        plt.grid(alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Precision-Recall curve saved to {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self,
                               feature_names: list = None,
                               top_n: int = 20,
                               save_path: str = None) -> None:
        """
        Plot feature importance (for tree-based models).
        
        Args:
            feature_names: Names of features
            top_n: Number of top features to plot
            save_path: Path to save the plot
        """
        if not hasattr(self.model, 'feature_importances_'):
            logger.warning("Model does not have feature_importances_ attribute")
            return
        
        importances = self.model.feature_importances_
        
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(len(importances))]
        
        # Get top features
        indices = np.argsort(importances)[-top_n:][::-1]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_importances)
        plt.yticks(range(len(top_features)), top_features)
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Feature Importance - {self.model_name}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
        
        plt.show()
    
    def cross_validation_score(self,
                              X: np.ndarray,
                              y: np.ndarray,
                              cv: int = 5,
                              scoring: str = 'roc_auc') -> Tuple[float, float]:
        """
        Calculate cross-validation score.
        
        Args:
            X: Features
            y: Target
            cv: Number of folds
            scoring: Scoring metric
            
        Returns:
            Tuple of (mean_score, std_score)
        """
        scores = cross_val_score(self.model, X, y, cv=cv, scoring=scoring)
        mean_score = scores.mean()
        std_score = scores.std()
        
        logger.info(f"Cross-validation {scoring}: {mean_score:.4f} (+/- {std_score:.4f})")
        
        return mean_score, std_score
    
    def get_summary_report(self,
                          X_test: np.ndarray,
                          y_test: np.ndarray) -> Dict[str, Any]:
        """
        Get comprehensive evaluation summary.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary with evaluation summary
        """
        self.calculate_metrics(X_test, y_test)
        
        summary = {
            'model_name': self.model_name,
            'metrics': self.metrics,
            'confusion_matrix': self.cm.tolist(),
            'roc_auc_score': self.roc_auc
        }
        
        return summary
