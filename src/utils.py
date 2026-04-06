"""
Utility functions for the churn prediction project.
"""

import os
import yaml
import logging
import joblib
import json
from typing import Any, Dict, List
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime


def load_config(config_path: str = 'config/config.yaml') -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to the config YAML file
        
    Returns:
        Dictionary containing configuration
        
    Raises:
        FileNotFoundError: If config file not found
        yaml.YAMLError: If YAML is malformed
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing config file: {str(e)}")


def setup_logging(log_file: str = 'logs/churn_prediction.log', 
                  level: str = 'INFO') -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        log_file: Path to log file
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        
    Returns:
        Configured logger instance
    """
    # Create logs directory if it doesn't exist
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Setup logging format
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, level),
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def save_model(model: Any, model_path: str, metadata: Dict[str, Any] = None) -> None:
    """
    Save trained model to disk using joblib.
    
    Args:
        model: Trained model object
        model_path: Path to save the model
        metadata: Optional metadata dictionary to save with model
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    joblib.dump(model, model_path)
    
    # Save metadata if provided
    if metadata:
        metadata_path = model_path.replace('.pkl', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)


def load_model(model_path: str) -> Any:
    """
    Load trained model from disk.
    
    Args:
        model_path: Path to the saved model
        
    Returns:
        Loaded model object
        
    Raises:
        FileNotFoundError: If model file not found
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    return joblib.load(model_path)


def load_metadata(model_path: str) -> Dict[str, Any]:
    """
    Load model metadata.
    
    Args:
        model_path: Path to the saved model
        
    Returns:
        Metadata dictionary
    """
    metadata_path = model_path.replace('.pkl', '_metadata.json')
    
    if not os.path.exists(metadata_path):
        return {}
    
    with open(metadata_path, 'r') as f:
        return json.load(f)


def save_preprocessor(preprocessor: Any, preprocessor_path: str) -> None:
    """
    Save data preprocessor (scaler, encoder).
    
    Args:
        preprocessor: Preprocessor object (e.g., StandardScaler)
        preprocessor_path: Path to save the preprocessor
    """
    os.makedirs(os.path.dirname(preprocessor_path), exist_ok=True)
    joblib.dump(preprocessor, preprocessor_path)


def load_preprocessor(preprocessor_path: str) -> Any:
    """
    Load data preprocessor.
    
    Args:
        preprocessor_path: Path to the saved preprocessor
        
    Returns:
        Loaded preprocessor object
    """
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"Preprocessor file not found: {preprocessor_path}")
    
    return joblib.load(preprocessor_path)


def create_model_version(base_path: str = 'models') -> str:
    """
    Create a new model version directory with timestamp.
    
    Args:
        base_path: Base directory for models
        
    Returns:
        Path to new version directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    version_path = os.path.join(base_path, f"model_{timestamp}")
    os.makedirs(version_path, exist_ok=True)
    return version_path


def ensure_dirs(*dirs: str) -> None:
    """
    Ensure specified directories exist.
    
    Args:
        *dirs: Variable number of directory paths
    """
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)


def get_file_size(file_path: str) -> str:
    """
    Get human-readable file size.
    
    Args:
        file_path: Path to file
        
    Returns:
        Formatted file size string
    """
    size_bytes = os.path.getsize(file_path)
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} TB"


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get summary statistics of dataset.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary containing summary statistics
    """
    summary = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
        'duplicates': len(df) - len(df.drop_duplicates()),
    }
    return summary


def print_section(title: str, char: str = "=") -> None:
    """
    Print formatted section header.
    
    Args:
        title: Section title
        char: Character to use for border
    """
    border = char * (len(title) + 4)
    print(f"\n{border}")
    print(f"{char} {title} {char}")
    print(f"{border}\n")
