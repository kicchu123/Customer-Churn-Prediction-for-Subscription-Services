"""
Data preprocessing module for handling missing values, encoding, and scaling.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Handles data preprocessing including encoding, scaling, and missing value treatment.
    """
    
    def __init__(self, 
                 numerical_features: List[str] = None,
                 categorical_features: List[str] = None,
                 scaling_method: str = 'standard',
                 encoding_method: str = 'onehot',
                 handle_missing: str = 'mean'):
        """
        Initialize preprocessor.
        
        Args:
            numerical_features: List of numerical column names
            categorical_features: List of categorical column names
            scaling_method: 'standard' or 'minmax'
            encoding_method: 'onehot' or 'label'
            handle_missing: 'mean', 'median', or 'drop'
        """
        self.numerical_features = numerical_features or []
        self.categorical_features = categorical_features or []
        self.scaling_method = scaling_method
        self.encoding_method = encoding_method
        self.handle_missing = handle_missing
        self.preprocessor = None
        self.label_encoder = None
        self.target_encoder = None
        
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with missing values handled
        """
        df = df.copy()
        
        # Log missing values
        missing_info = df.isnull().sum()
        if missing_info.sum() > 0:
            logger.warning(f"Missing values detected:\n{missing_info[missing_info > 0]}")
        
        if self.handle_missing == 'mean':
            df[self.numerical_features] = df[self.numerical_features].fillna(
                df[self.numerical_features].mean()
            )
        elif self.handle_missing == 'median':
            df[self.numerical_features] = df[self.numerical_features].fillna(
                df[self.numerical_features].median()
            )
        elif self.handle_missing == 'drop':
            df = df.dropna()
        
        # Fill categorical missing values with mode
        for col in self.categorical_features:
            if col in df.columns:
                df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown', inplace=True)
        
        return df
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'DataPreprocessor':
        """
        Fit preprocessor on training data.
        
        Args:
            X: Input features
            y: Target variable (optional)
            
        Returns:
            Self for chaining
        """
        # Handle missing values
        X = self.handle_missing_values(X)
        
        # Build preprocessing pipeline
        preprocessor_list = []
        
        # Numerical preprocessing
        if self.numerical_features:
            if self.scaling_method == 'standard':
                scaler = StandardScaler()
            elif self.scaling_method == 'minmax':
                scaler = MinMaxScaler()
            else:
                raise ValueError(f"Unknown scaling method: {self.scaling_method}")
            
            preprocessor_list.append(('num', scaler, self.numerical_features))
        
        # Categorical preprocessing
        if self.categorical_features:
            if self.encoding_method == 'onehot':
                encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            elif self.encoding_method == 'label':
                encoder = LabelEncoder()
            else:
                raise ValueError(f"Unknown encoding method: {self.encoding_method}")
            
            preprocessor_list.append(('cat', encoder, self.categorical_features))
        
        # Create composite transformer
        self.preprocessor = ColumnTransformer(preprocessor_list, remainder='drop')
        self.preprocessor.fit(X[self.numerical_features + self.categorical_features])
        
        # Fit target encoder if target is provided
        if y is not None and isinstance(y, pd.Series):
            if y.dtype == 'object':
                self.target_encoder = LabelEncoder()
                self.target_encoder.fit(y)
        
        logger.info("Preprocessor fitted successfully")
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform data using fitted preprocessor.
        
        Args:
            X: Input features
            
        Returns:
            Transformed features as numpy array
        """
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        
        # Handle missing values
        X = self.handle_missing_values(X)
        
        # Transform
        X_transformed = self.preprocessor.transform(X[self.numerical_features + self.categorical_features])
        
        logger.info(f"Data transformed. Shape: {X_transformed.shape}")
        return X_transformed
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        """
        Fit and transform data in one step.
        
        Args:
            X: Input features
            y: Target variable (optional)
            
        Returns:
            Transformed features as numpy array
        """
        return self.fit(X, y).transform(X)
    
    def transform_target(self, y: pd.Series) -> np.ndarray:
        """
        Transform target variable if it's categorical.
        
        Args:
            y: Target variable
            
        Returns:
            Transformed target
        """
        if self.target_encoder is None:
            if y.dtype == 'object':
                self.target_encoder = LabelEncoder()
                return self.target_encoder.fit_transform(y)
            return y.values
        else:
            return self.target_encoder.transform(y)
    
    def get_feature_names(self) -> List[str]:
        """
        Get names of transformed features.
        
        Returns:
            List of feature names
        """
        if self.preprocessor is None:
            return self.numerical_features + self.categorical_features
        
        feature_names = []
        
        # Get numerical feature names
        feature_names.extend(self.numerical_features)
        
        # Get categorical feature names from one-hot encoder
        if self.encoding_method == 'onehot' and self.categorical_features:
            # Get feature names from the transformer
            cat_transformer = self.preprocessor.named_transformers_['cat']
            cat_names = cat_transformer.get_feature_names_out(self.categorical_features)
            feature_names.extend(cat_names)
        
        return feature_names


def preprocess_pipeline(df: pd.DataFrame,
                       numerical_features: List[str],
                       categorical_features: List[str],
                       target_column: str = 'Churn',
                       scaling_method: str = 'standard',
                       encoding_method: str = 'onehot',
                       test_size: float = 0.2,
                       random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, DataPreprocessor]:
    """
    Complete preprocessing pipeline.
    
    Args:
        df: Input DataFrame
        numerical_features: List of numerical column names
        categorical_features: List of categorical column names
        target_column: Name of target column
        scaling_method: Scaling method
        encoding_method: Encoding method
        test_size: Test set size (0-1)
        random_state: Random seed
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, preprocessor)
    """
    from sklearn.model_selection import train_test_split
    
    logger.info(f"Starting preprocessing pipeline. Dataset shape: {df.shape}")
    
    # Prepare features and target
    X = df[numerical_features + categorical_features].copy()
    y = df[target_column].copy()
    
    # Convert target to binary if needed
    if y.dtype == 'object':
        y = (y == 'Yes').astype(int)  # Convert 'Yes'/'No' to 1/0
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    logger.info(f"Churn distribution - Train: {(y_train == 1).sum() / len(y_train) * 100:.2f}%, Test: {(y_test == 1).sum() / len(y_test) * 100:.2f}%")
    
    # Create and fit preprocessor
    preprocessor = DataPreprocessor(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        scaling_method=scaling_method,
        encoding_method=encoding_method
    )
    
    X_train_processed = preprocessor.fit_transform(X_train, y_train)
    X_test_processed = preprocessor.transform(X_test)
    
    logger.info(f"Preprocessing complete. Transformed shape: {X_train_processed.shape}")
    
    return X_train_processed, X_test_processed, y_train.values, y_test.values, preprocessor
