"""
Prediction module for making predictions on new data.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Union
import logging
import json

logger = logging.getLogger(__name__)


class ChurnPredictor:
    """
    Makes churn predictions for new customer data.
    """
    
    def __init__(self,
                 model: Any,
                 preprocessor: Any,
                 feature_names: list = None):
        """
        Initialize predictor.
        
        Args:
            model: Trained model
            preprocessor: Fitted preprocessor (scaler + encoder)
            feature_names: List of feature names
        """
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = feature_names or []
    
    def predict_single(self,
                       customer_data: Dict[str, Any],
                       return_probability: bool = True) -> Dict[str, Any]:
        """
        Make prediction for a single customer.
        
        Args:
            customer_data: Dictionary with customer features
            return_probability: Whether to return churn probability
            
        Returns:
            Dictionary with prediction result
        """
        # Convert to DataFrame
        df = pd.DataFrame([customer_data])
        
        # Preprocess
        X_processed = self.preprocessor.transform(df)
        
        # Make prediction
        churn_pred = self.model.predict(X_processed)[0]
        churn_prob = None
        
        if return_probability and hasattr(self.model, 'predict_proba'):
            churn_prob = self.model.predict_proba(X_processed)[0, 1]
        
        result = {
            'churn_prediction': int(churn_pred),
            'churn_label': 'Churn' if churn_pred == 1 else 'No Churn',
            'churn_probability': float(churn_prob) if churn_prob is not None else None,
            'confidence': float(max(churn_prob, 1 - churn_prob)) if churn_prob is not None else None
        }
        
        logger.info(f"Prediction: {result}")
        return result
    
    def predict_batch(self,
                      customer_data: Union[pd.DataFrame, list],
                      return_probability: bool = True) -> pd.DataFrame:
        """
        Make predictions for multiple customers.
        
        Args:
            customer_data: DataFrame or list of dictionaries
            return_probability: Whether to return probabilities
            
        Returns:
            DataFrame with predictions
        """
        # Convert to DataFrame
        if isinstance(customer_data, list):
            df = pd.DataFrame(customer_data)
        else:
            df = customer_data.copy()
        
        # Preprocess
        X_processed = self.preprocessor.transform(df)
        
        # Make predictions
        churn_preds = self.model.predict(X_processed)
        
        results = pd.DataFrame({
            'churn_prediction': churn_preds,
            'churn_label': ['Churn' if pred == 1 else 'No Churn' for pred in churn_preds]
        })
        
        if return_probability and hasattr(self.model, 'predict_proba'):
            churn_probs = self.model.predict_proba(X_processed)[:, 1]
            results['churn_probability'] = churn_probs
            results['confidence'] = results['churn_probability'].apply(
                lambda x: max(x, 1 - x)
            )
        
        logger.info(f"Batch prediction complete. {len(results)} predictions made.")
        return results
    
    def predict_from_json(self,
                         json_data: str,
                         return_probability: bool = True) -> Dict[str, Any]:
        """
        Make prediction from JSON string.
        
        Args:
            json_data: JSON string with customer data
            return_probability: Whether to return probability
            
        Returns:
            Prediction result
        """
        customer_data = json.loads(json_data)
        return self.predict_single(customer_data, return_probability)
    
    def explain_prediction(self,
                          customer_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Provide explanation for prediction (basic).
        
        Args:
            customer_data: Customer features
            
        Returns:
            Explanation dictionary
        """
        prediction = self.predict_single(customer_data)
        
        explanation = {
            'prediction': prediction,
            'high_risk_factors': [],
            'protective_factors': []
        }
        
        # Simple rule-based explanation
        if 'Contract' in customer_data and customer_data['Contract'] == 'Month-to-month':
            explanation['high_risk_factors'].append('Month-to-month contract (higher churn risk)')
        
        if 'MonthlyCharges' in customer_data and customer_data['MonthlyCharges'] > 70:
            explanation['high_risk_factors'].append('High monthly charges')
        
        if 'tenure' in customer_data and customer_data['tenure'] < 12:
            explanation['high_risk_factors'].append('New customer (low tenure)')
        
        if 'InternetService' in customer_data and customer_data['InternetService'] == 'Fiber optic':
            explanation['high_risk_factors'].append('Fiber optic service (higher churn)')
        
        if 'TechSupport' in customer_data and customer_data['TechSupport'] == 'Yes':
            explanation['protective_factors'].append('Has technical support')
        
        if 'Contract' in customer_data and customer_data['Contract'] in ['One year', 'Two year']:
            explanation['protective_factors'].append('Long-term contract (lower churn risk)')
        
        if 'tenure' in customer_data and customer_data['tenure'] > 24:
            explanation['protective_factors'].append('Established customer (high tenure)')
        
        return explanation
    
    def get_risk_level(self, churn_probability: float) -> str:
        """
        Categorize churn probability into risk level.
        
        Args:
            churn_probability: Predicted churn probability (0-1)
            
        Returns:
            Risk level string
        """
        if churn_probability < 0.3:
            return 'Low'
        elif churn_probability < 0.6:
            return 'Medium'
        else:
            return 'High'
    
    def score_customers_for_retention(self,
                                     customer_data: Union[pd.DataFrame, list],
                                     return_explanation: bool = False) -> pd.DataFrame:
        """
        Score customers for retention priority.
        
        Args:
            customer_data: Customer data
            return_explanation: Include risk factor explanations
            
        Returns:
            DataFrame with retention scores
        """
        predictions = self.predict_batch(customer_data)
        
        # Add risk level
        predictions['risk_level'] = predictions['churn_probability'].apply(self.get_risk_level)
        
        # Calculate retention score (inverse of churn probability)
        predictions['retention_score'] = 1 - predictions['churn_probability']
        
        # Sort by churn probability (highest first)
        predictions = predictions.sort_values('churn_probability', ascending=False)
        
        logger.info(f"Risk distribution:\n{predictions['risk_level'].value_counts()}")
        
        return predictions
