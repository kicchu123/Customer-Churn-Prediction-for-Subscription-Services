"""
Module for generating synthetic customer churn dataset.
"""

import pandas as pd
import numpy as np
from typing import Tuple
import os
import logging

logger = logging.getLogger(__name__)


def generate_synthetic_data(n_samples: int = 7000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate realistic synthetic customer churn dataset.
    
    Args:
        n_samples: Number of customer records to generate
        random_state: Random seed for reproducibility
        
    Returns:
        DataFrame with customer data and churn labels
    """
    np.random.seed(random_state)
    
    data = {
        'customerID': [f'cust_{i:05d}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.84, 0.16]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples, p=[0.48, 0.52]),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.30, 0.70]),
        'tenure': np.clip(np.random.exponential(scale=30, size=n_samples), 0, 72),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.90, 0.10]),
        'MultipleLines': np.random.choice(['No', 'Yes', 'No phone service'], n_samples, p=[0.42, 0.42, 0.16]),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.35, 0.35, 0.30]),
        'OnlineSecurity': np.random.choice(['No', 'Yes', 'No internet service'], n_samples, p=[0.60, 0.20, 0.20]),
        'OnlineBackup': np.random.choice(['No', 'Yes', 'No internet service'], n_samples, p=[0.60, 0.20, 0.20]),
        'DeviceProtection': np.random.choice(['No', 'Yes', 'No internet service'], n_samples, p=[0.60, 0.20, 0.20]),
        'TechSupport': np.random.choice(['No', 'Yes', 'No internet service'], n_samples, p=[0.60, 0.20, 0.20]),
        'StreamingTV': np.random.choice(['No', 'Yes', 'No internet service'], n_samples, p=[0.60, 0.20, 0.20]),
        'StreamingMovies': np.random.choice(['No', 'Yes', 'No internet service'], n_samples, p=[0.60, 0.20, 0.20]),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.24, 0.21]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples, p=[0.74, 0.26]),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], 
                                         n_samples, p=[0.30, 0.23, 0.23, 0.24]),
    }
    
    df = pd.DataFrame(data)
    
    # Generate MonthlyCharges and TotalCharges with correlation to tenure
    df['MonthlyCharges'] = np.clip(
        np.random.normal(loc=65, scale=30, size=n_samples) + 
        np.random.choice([0, 20, 40], n_samples, p=[0.4, 0.35, 0.25]),  # Service bundles
        20, 140
    )
    
    df['TotalCharges'] = df['MonthlyCharges'] * df['tenure']
    
    # Add some random variation
    df['TotalCharges'] = df['TotalCharges'] + np.random.normal(0, 50, n_samples)
    df['TotalCharges'] = np.clip(df['TotalCharges'], 0, None)
    
    # Generate Churn target variable with realistic patterns
    df['Churn'] = generate_churn_labels(df, random_state)
    
    # Convert strings to category for consistency
    categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                       'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                       'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
                       'PaperlessBilling', 'PaymentMethod', 'Churn']
    
    for col in categorical_cols:
        df[col] = df[col].astype('category')
    
    return df


def generate_churn_labels(df: pd.DataFrame, random_state: int = 42) -> np.ndarray:
    """
    Generate churn labels based on customer characteristics.
    
    Args:
        df: DataFrame with customer features
        random_state: Random seed
        
    Returns:
        Array of churn labels (0 or 1)
    """
    np.random.seed(random_state)
    
    churn_prob = np.zeros(len(df))
    
    # Month-to-month contracts have higher churn
    churn_prob[df['Contract'] == 'Month-to-month'] += 0.30
    churn_prob[df['Contract'] == 'One year'] += 0.10
    churn_prob[df['Contract'] == 'Two year'] += 0.02
    
    # Lower tenure = higher churn
    churn_prob += (1 - np.exp(-1.0 * df['tenure'] / 12)) * -0.20
    
    # Internet service type affects churn
    churn_prob[df['InternetService'] == 'Fiber optic'] += 0.10
    churn_prob[df['InternetService'] == 'No'] -= 0.15
    
    # Higher monthly charges = slightly higher churn
    churn_prob += (df['MonthlyCharges'] / 150) * 0.10
    
    # Having services reduces churn
    service_cols = ['OnlineSecurity', 'OnlineBackup', 'TechSupport']
    for col in service_cols:
        churn_prob[df[col] == 'Yes'] -= 0.08
    
    # Electronic check payment = higher churn
    churn_prob[df['PaymentMethod'] == 'Electronic check'] += 0.15
    
    # Clamp probabilities
    churn_prob = np.clip(churn_prob, 0.05, 0.75)
    
    # Generate binary labels
    churn_labels = (np.random.random(len(df)) < churn_prob).astype(int)
    
    return churn_labels


def save_dataset(df: pd.DataFrame, output_path: str) -> None:
    """
    Save dataset to CSV file.
    
    Args:
        df: DataFrame to save
        output_path: Path to save CSV
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Dataset saved to {output_path}")
    logger.info(f"Shape: {df.shape}")
    logger.info(f"Churn rate: {(df['Churn'] == 'Yes').sum() / len(df) * 100:.2f}%")


def load_or_generate_data(data_path: str = 'data/raw/customer_churn_data.csv',
                         n_samples: int = 7000,
                         random_state: int = 42) -> pd.DataFrame:
    """
    Load dataset from file or generate synthetic data.
    
    Args:
        data_path: Path to dataset
        n_samples: Number of samples to generate if file doesn't exist
        random_state: Random seed
        
    Returns:
        Dataset DataFrame
    """
    if os.path.exists(data_path):
        logger.info(f"Loading dataset from {data_path}")
        df = pd.read_csv(data_path)
    else:
        logger.info(f"Generating synthetic dataset with {n_samples} samples")
        df = generate_synthetic_data(n_samples=n_samples, random_state=random_state)
        save_dataset(df, data_path)
    
    return df
