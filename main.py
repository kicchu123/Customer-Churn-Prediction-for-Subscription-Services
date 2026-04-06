"""
Main training script to orchestrate the complete ML pipeline.
"""

import os
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import (
    load_config, setup_logging, save_model, save_preprocessor,
    create_model_version, print_section
)
from src.data_generator import load_or_generate_data
from src.feature_engineering import create_feature_set
from src.data_preprocessing import preprocess_pipeline, DataPreprocessor
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator

logger = logging.getLogger(__name__)


def main():
    """
    Execute the complete machine learning pipeline.
    """
    # Load configuration
    config = load_config('config/config.yaml')
    
    # Setup logging
    setup_logging(
        log_file=config['logging']['log_file'],
        level=config['logging']['level']
    )
    
    logger.info("="*80)
    logger.info("CUSTOMER CHURN PREDICTION - TRAINING PIPELINE")
    logger.info("="*80)
    
    # Step 1: Load or generate data
    print_section("STEP 1: DATA LOADING")
    df = load_or_generate_data(
        data_path=config['data']['raw_path'],
        n_samples=7000,
        random_state=config['data']['random_state']
    )
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Churn distribution:\n{df[config['features']['target']].value_counts()}")
    
    # Step 2: Feature Engineering
    print_section("STEP 2: FEATURE ENGINEERING")
    df = create_feature_set(df, include_engineered=True)
    logger.info(f"Dataset shape after feature engineering: {df.shape}")
    
    # Step 3: Data Preprocessing
    print_section("STEP 3: DATA PREPROCESSING")
    X_train, X_test, y_train, y_test, preprocessor = preprocess_pipeline(
        df=df,
        numerical_features=config['features']['numerical_features'],
        categorical_features=config['features']['categorical_features'],
        target_column=config['features']['target'],
        scaling_method=config['preprocessing']['scaling_method'],
        encoding_method=config['preprocessing']['encoding_method'],
        test_size=config['data']['test_size'],
        random_state=config['data']['random_state']
    )
    
    # Step 4: Model Training
    print_section("STEP 4: MODEL TRAINING")
    trainer = ModelTrainer(
        random_state=config['model']['random_state'],
        n_jobs=config['model']['n_jobs']
    )
    
    models_to_train = ['logistic_regression', 'random_forest']
    try:
        import xgboost
        models_to_train.append('xgboost')
    except ImportError:
        logger.warning("XGBoost not available")
    
    trained_models = trainer.train_multiple_models(X_train, y_train, models_to_train)
    
    # Step 5: Hyperparameter Tuning (Optional)
    if config['model']['hyperparameter_tuning']['enabled']:
        print_section("STEP 5: HYPERPARAMETER TUNING")
        
        best_model_tuned, best_params = trainer.hyperparameter_tuning(
            X_train, y_train,
            model_type='random_forest',
            method=config['model']['hyperparameter_tuning']['method'],
            cv_folds=config['model']['hyperparameter_tuning']['cv_folds'],
            n_iter=config['model']['hyperparameter_tuning']['n_iter']
        )
        trainer.trained_models['random_forest_tuned'] = best_model_tuned
    
    # Step 6: Model Evaluation
    print_section("STEP 6: MODEL EVALUATION & COMPARISON")
    comparison_results = trainer.compare_models(X_test, y_test)
    
    # Detailed evaluation of best model
    print_section("STEP 7: DETAILED EVALUATION")
    evaluator = ModelEvaluator(trainer.best_model, "Best Model")
    evaluator.calculate_metrics(X_test, y_test)
    evaluator.print_classification_report(X_test, y_test)
    
    # Step 8: Save Models and Preprocessor
    print_section("STEP 8: SAVING MODELS & ARTIFACTS")
    
    if config['versioning']['enabled']:
        model_version_dir = create_model_version(config['versioning']['models_dir'])
    else:
        model_version_dir = config['versioning']['models_dir']
    
    os.makedirs(model_version_dir, exist_ok=True)
    
    # Save best model
    best_model_path = os.path.join(model_version_dir, 'best_model.pkl')
    save_model(
        trainer.best_model,
        best_model_path,
        metadata={
            'model_type': type(trainer.best_model).__name__,
            'metrics': evaluator.metrics,
            'training_samples': len(X_train),
            'test_samples': len(X_test),
            'features': config['features']['numerical_features'] + config['features']['categorical_features']
        }
    )
    
    # Save all models
    if config['versioning']['save_all_models']:
        for model_name, model in trainer.trained_models.items():
            model_path = os.path.join(model_version_dir, f"{model_name}.pkl")
            save_model(model, model_path)
    
    # Save preprocessor
    preprocessor_path = os.path.join(model_version_dir, 'preprocessor.pkl')
    save_preprocessor(preprocessor, preprocessor_path)
    
    logger.info(f"All artifacts saved to {model_version_dir}")
    
    # Final Summary
    print_section("TRAINING COMPLETE - SUMMARY")
    logger.info(f"Best Model: {type(trainer.best_model).__name__}")
    logger.info(f"ROC-AUC Score: {trainer.best_score:.4f}")
    logger.info(f"Model saved to: {best_model_path}")
    logger.info(f"Preprocessor saved to: {preprocessor_path}")
    
    return {
        'model': trainer.best_model,
        'preprocessor': preprocessor,
        'metrics': evaluator.metrics,
        'comparison_results': comparison_results,
        'model_path': best_model_path,
        'preprocessor_path': preprocessor_path
    }


if __name__ == "__main__":
    try:
        results = main()
        logger.info("\nPipeline completed successfully!")
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}", exc_info=True)
        sys.exit(1)
