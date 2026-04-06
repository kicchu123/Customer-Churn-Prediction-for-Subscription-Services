"""
Feature engineering module for creating meaningful features from raw data.
"""

import pandas as pd
import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Handles feature engineering and creation of meaningful features.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize feature engineer.
        
        Args:
            df: Input DataFrame
        """
        self.df = df.copy()
        self.engineered_features = {}
    
    def create_tenure_groups(self) -> pd.DataFrame:
        """
        Create tenure groups/bins.
        
        Returns:
            DataFrame with tenure_group feature
        """
        self.df['tenure_group'] = pd.cut(
            self.df['tenure'],
            bins=[0, 12, 24, 48, 72],
            labels=['0-1y', '1-2y', '2-4y', '4y+']
        )
        logger.info("Created tenure_group feature")
        return self.df
    
    def create_avg_monthly_spend(self) -> pd.DataFrame:
        """
        Create average monthly spend feature.
        
        Returns:
            DataFrame with avg_monthly_spend feature
        """
        # Use MonthlyCharges directly or calculate from TotalCharges
        if 'MonthlyCharges' in self.df.columns:
            self.df['avg_monthly_spend'] = self.df['MonthlyCharges']
        elif 'TotalCharges' in self.df.columns and 'tenure' in self.df.columns:
            self.df['avg_monthly_spend'] = self.df['TotalCharges'] / (self.df['tenure'] + 1)
        
        logger.info("Created avg_monthly_spend feature")
        return self.df
    
    def create_total_services(self) -> pd.DataFrame:
        """
        Create feature counting total services used.
        
        Returns:
            DataFrame with total_services feature
        """
        service_cols = [
            'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'StreamingTV', 'StreamingMovies'
        ]
        
        # Filter to only columns that exist
        service_cols = [col for col in service_cols if col in self.df.columns]
        
        if service_cols:
            self.df['total_services'] = (self.df[service_cols] == 'Yes').sum(axis=1)
            logger.info("Created total_services feature")
        
        return self.df
    
    def create_has_tech_support(self) -> pd.DataFrame:
        """
        Create indicator for having technical support.
        
        Returns:
            DataFrame with has_tech_support feature
        """
        if 'TechSupport' in self.df.columns:
            self.df['has_tech_support'] = (self.df['TechSupport'] == 'Yes').astype(int)
            logger.info("Created has_tech_support feature")
        
        return self.df
    
    def create_is_month_to_month(self) -> pd.DataFrame:
        """
        Create indicator for month-to-month contract.
        
        Returns:
            DataFrame with is_month_to_month feature
        """
        if 'Contract' in self.df.columns:
            self.df['is_month_to_month'] = (self.df['Contract'] == 'Month-to-month').astype(int)
            logger.info("Created is_month_to_month feature")
        
        return self.df
    
    def create_high_charges(self, threshold: float = 70) -> pd.DataFrame:
        """
        Create indicator for high monthly charges.
        
        Args:
            threshold: Threshold for high charges
            
        Returns:
            DataFrame with high_charges feature
        """
        if 'MonthlyCharges' in self.df.columns:
            self.df['high_charges'] = (self.df['MonthlyCharges'] > threshold).astype(int)
            logger.info(f"Created high_charges feature (threshold: {threshold})")
        
        return self.df
    
    def create_internet_fiber(self) -> pd.DataFrame:
        """
        Create indicator for fiber optic internet.
        
        Returns:
            DataFrame with internet_fiber feature
        """
        if 'InternetService' in self.df.columns:
            self.df['internet_fiber'] = (self.df['InternetService'] == 'Fiber optic').astype(int)
            logger.info("Created internet_fiber feature")
        
        return self.df
    
    def create_engagement_score(self) -> pd.DataFrame:
        """
        Create engagement score based on services and tenure.
        
        Returns:
            DataFrame with engagement_score feature
        """
        service_cols = [
            'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'StreamingTV', 'StreamingMovies'
        ]
        service_cols = [col for col in service_cols if col in self.df.columns]
        
        if service_cols and 'tenure' in self.df.columns:
            services_used = (self.df[service_cols] == 'Yes').sum(axis=1)
            tenure_months = self.df['tenure']
            
            # Engagement = (services_used / total_services) * tenure_factor
            self.df['engagement_score'] = (services_used / len(service_cols)) * np.log1p(tenure_months / 12)
            self.df['engagement_score'] = self.df['engagement_score'].fillna(0)
            logger.info("Created engagement_score feature")
        
        return self.df
    
    def create_churn_risk_score(self) -> pd.DataFrame:
        """
        Create churn risk score based on key indicators.
        
        Returns:
            DataFrame with churn_risk_score feature
        """
        risk_score = pd.Series(np.zeros(len(self.df)))
        
        # Risk factors
        if 'Contract' in self.df.columns:
            risk_score += (self.df['Contract'] == 'Month-to-month').astype(int) * 0.3
        
        if 'InternetService' in self.df.columns:
            risk_score += (self.df['InternetService'] == 'Fiber optic').astype(int) * 0.2
        
        if 'tenure' in self.df.columns:
            risk_score += (self.df['tenure'] < 12).astype(int) * 0.25
        
        if 'MonthlyCharges' in self.df.columns:
            risk_score += ((self.df['MonthlyCharges'] > self.df['MonthlyCharges'].quantile(0.75)).astype(int)) * 0.15
        
        # Protective factors
        service_cols = [
            'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'StreamingTV', 'StreamingMovies'
        ]
        service_cols = [col for col in service_cols if col in self.df.columns]
        if service_cols:
            risk_score -= ((self.df[service_cols] == 'Yes').sum(axis=1) > 2).astype(int) * 0.2
        
        # Normalize
        risk_score = np.clip(risk_score, 0, 1)
        self.df['churn_risk_score'] = risk_score
        logger.info("Created churn_risk_score feature")
        
        return self.df
    
    def engineer_all_features(self) -> pd.DataFrame:
        """
        Apply all feature engineering steps.
        
        Returns:
            DataFrame with all engineered features
        """
        logger.info("Starting feature engineering...")
        
        self.create_tenure_groups()
        self.create_avg_monthly_spend()
        self.create_total_services()
        self.create_has_tech_support()
        self.create_is_month_to_month()
        self.create_high_charges()
        self.create_internet_fiber()
        self.create_engagement_score()
        self.create_churn_risk_score()
        
        logger.info(f"Feature engineering complete. Added features: {self.get_engineered_features()}")
        
        return self.df
    
    def get_engineered_features(self) -> List[str]:
        """
        Get list of engineered features.
        
        Returns:
            List of feature names
        """
        original_cols = set()  # Would need to track this
        engineered = [
            'tenure_group', 'avg_monthly_spend', 'total_services',
            'has_tech_support', 'is_month_to_month', 'high_charges',
            'internet_fiber', 'engagement_score', 'churn_risk_score'
        ]
        return [col for col in engineered if col in self.df.columns]


def create_feature_set(df: pd.DataFrame,
                      include_engineered: bool = True) -> pd.DataFrame:
    """
    Create complete feature set with optional engineered features.
    
    Args:
        df: Input DataFrame
        include_engineered: Whether to create engineered features
        
    Returns:
        DataFrame with feature set
    """
    if include_engineered:
        engineer = FeatureEngineer(df)
        df = engineer.engineer_all_features()
    
    return df
