"""
High-level API for the churn prediction system.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import load_config, load_model, load_preprocessor, setup_logging
from src.predict import ChurnPredictor
from src.data_generator import load_or_generate_data
import logging

logger = logging.getLogger(__name__)


def initialize_predictor():
    """
    Initialize the prediction system.
    
    Returns:
        ChurnPredictor instance
    """
    config = load_config('config/config.yaml')
    setup_logging(config['logging']['log_file'], config['logging']['level'])
    
    # Find latest model
    models_dir = config['versioning']['models_dir']
    if os.path.exists(models_dir):
        model_dirs = sorted([d for d in os.listdir(models_dir) if d.startswith('model_')])
        if model_dirs:
            latest_model_dir = os.path.join(models_dir, model_dirs[-1])
        else:
            latest_model_dir = models_dir
    else:
        latest_model_dir = models_dir
    
    model_path = os.path.join(latest_model_dir, 'best_model.pkl')
    preprocessor_path = os.path.join(latest_model_dir, 'preprocessor.pkl')
    
    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}")
        return None
    
    model = load_model(model_path)
    preprocessor = load_preprocessor(preprocessor_path)
    
    return ChurnPredictor(model, preprocessor)


def predict_churn(customer_data):
    """
    Predict churn for a customer.
    
    Args:
        customer_data: Dictionary with customer features
        
    Returns:
        Prediction result
    """
    predictor = initialize_predictor()
    if predictor is None:
        return {'error': 'Model not initialized'}
    
    return predictor.predict_single(customer_data)


def batch_predict(customer_list):
    """
    Batch predict churn for multiple customers.
    
    Args:
        customer_list: List of customer dictionaries
        
    Returns:
        DataFrame with predictions
    """
    predictor = initialize_predictor()
    if predictor is None:
        return None
    
    return predictor.predict_batch(customer_list)


if __name__ == "__main__":
    # Example usage
    config = load_config('config/config.yaml')
    
    # Test with sample data
    customer_example = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'No',
        'tenure': 24,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'DSL',
        'OnlineSecurity': 'Yes',
        'OnlineBackup': 'No',
        'DeviceProtection': 'Yes',
        'TechSupport': 'Yes',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': 'Two year',
        'PaperlessBilling': 'No',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 65.5,
        'TotalCharges': 1570.0,
    }
    
    result = predict_churn(customer_example)
    print("\nPrediction Result:")
    print(result)
