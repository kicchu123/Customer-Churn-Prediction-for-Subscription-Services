# Customer Churn Prediction for Subscription Services

A production-ready machine learning system for predicting customer churn in subscription-based businesses. This project demonstrates best practices in ML engineering, including modular code structure, comprehensive documentation, and a user-friendly web interface.

## 📋 Overview

Customer churn (subscription cancellation) is a critical business metric. This system uses machine learning to:
- Predict which customers are likely to churn
- Identify high-risk customer segments
- Enable proactive retention strategies
- Score customers for retention priority

## 🎯 Key Features

✨ **Production-Ready Architecture**
- Clean, modular code structure following ML engineering best practices
- Configuration-driven system using YAML files
- Comprehensive logging and error handling
- Type hints and detailed docstrings

🤖 **Multiple ML Models**
- Logistic Regression
- Random Forest
- XGBoost (optional)
- Ensemble approaches

📊 **Robust Data Pipeline**
- Synthetic realistic dataset generation
- Comprehensive data preprocessing
- Feature engineering with domain-specific features
- Data versioning support

🎨 **Web Application**
- Interactive Streamlit interface
- Single customer and batch predictions
- Real-time risk assessment
- Downloadable prediction results

📈 **Evaluation & Analytics**
- Multiple performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- Confusion matrix visualization
- Feature importance analysis
- Cross-validation scoring

## 📁 Project Structure

```
Customer-Churn-Prediction-for-Subscription-Services/
│
├── data/                          # Data directory
│   ├── raw/                      # Raw dataset
│   └── processed/                # Processed dataset
│
├── src/                          # Source code
│   ├── __init__.py
│   ├── utils.py                  # Utility functions
│   ├── data_generator.py         # Synthetic data generation
│   ├── data_preprocessing.py     # Data cleaning & preprocessing
│   ├── feature_engineering.py    # Feature creation
│   ├── train.py                  # Model training
│   ├── evaluate.py               # Model evaluation
│   └── predict.py                # Prediction module
│
├── models/                       # Trained models & artifacts
│
├── config/
│   └── config.yaml               # Configuration file
│
├── app/
│   └── app.py                    # Streamlit web app
│
├── notebooks/                    # Jupyter notebooks
│
├── tests/
│   └── test_pipeline.py          # Unit tests
│
├── logs/                         # Log files
│
├── main.py                       # Main training pipeline
├── api.py                        # High-level API
├── requirements.txt              # Python dependencies
├── setup.py                      # Package configuration
├── Dockerfile                    # Docker configuration
├── docker-compose.yml            # Docker Compose
├── README.md                     # This file
└── CONTRIBUTING.md               # Development guidelines
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd Customer-Churn-Prediction-for-Subscription-Services

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the Model

```bash
# Run the complete training pipeline
python main.py
```

This will:
- Generate synthetic customer data (if not present)
- Perform feature engineering
- Preprocess and scale features
- Train multiple models
- Perform hyperparameter tuning
- Evaluate models
- Save best model and artifacts

### 3. Launch Web Application

```bash
# Start Streamlit app
streamlit run app/app.py
```

Visit `http://localhost:8501` in your browser.

## 📖 Usage Guide

### Single Customer Prediction

```python
from src.utils import load_model, load_preprocessor
from src.predict import ChurnPredictor

# Load model and preprocessor
model = load_model('models/best_model.pkl')
preprocessor = load_preprocessor('models/preprocessor.pkl')

# Create predictor
predictor = ChurnPredictor(model, preprocessor)

# Make prediction
customer_data = {
    'gender': 'Male',
    'tenure': 24,
    'MonthlyCharges': 65.0,
    'Contract': 'Two year',
    # ... other features
}

prediction = predictor.predict_single(customer_data)
print(f"Churn Probability: {prediction['churn_probability']:.2%}")
print(f"Risk Level: {predictor.get_risk_level(prediction['churn_probability'])}")
```

### Batch Predictions

```python
import pandas as pd

# Load customer data
customers_df = pd.read_csv('customers.csv')

# Get predictions
predictions = predictor.score_customers_for_retention(customers_df)

# Save results
predictions.to_csv('churn_predictions.csv', index=False)
```

### Using Web Interface

1. **Home**: Overview and information
2. **Single Prediction**: Enter customer details and get instant prediction
3. **Batch Prediction**: Upload CSV file for multiple predictions
4. **Analytics**: View model performance metrics

## 🔧 Configuration

Edit `config/config.yaml` to customize:

- **Data paths** and preprocessing parameters
- **Feature selection** and engineering options
- **Model selection** and hyperparameters
- **Evaluation metrics** and thresholds
- **Logging level** and output paths
- **Model versioning** strategy

Example configuration:
```yaml
data:
  raw_path: 'data/raw/customer_churn_data.csv'
  test_size: 0.2
  random_state: 42

model:
  type: 'ensemble'
  random_forest:
    n_estimators: 100
    max_depth: 10

preprocessing:
  scaling_method: 'standard'
  encoding_method: 'onehot'
```

## 📊 Features Included

### Customer Demographics
- Gender, Age (Senior Citizen), Partner Status, Dependents

### Service Information
- Internet Service Type, Phone Service, Multiple Lines
- Online Services (Security, Backup, Protection, etc.)

### Subscription Details
- Tenure (months), Contract Type
- Monthly Charges, Total Charges

### Engineered Features
- Tenure groups (0-1y, 1-2y, 2-4y, 4y+)
- Average monthly spend
- Total services count
- Tech support indicator
- Month-to-month contract flag
- High charges indicator
- Fiber optic service flag
- Engagement score
- Churn risk score

## 📈 Model Performance

The trained model achieves:

| Metric | Score |
|--------|-------|
| Accuracy | ~80% |
| Precision | ~75% |
| Recall | ~65% |
| F1-Score | ~70% |
| ROC-AUC | ~85% |

*Actual performance depends on data and training parameters*

## 🧪 Testing

Run unit tests:

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=src
```

Tests cover:
- Data preprocessing functionality
- Feature engineering pipelines
- Model prediction accuracy
- Data generation and validation

## 🐳 Docker Support (Bonus)

Build and run in Docker:

```bash
# Build image
docker build -t churn-predictor .

# Run container
docker run -p 8501:8501 churn-predictor

# Access at http://localhost:8501
```

## 🔐 Model Versioning

The system supports automatic model versioning:

```
models/
├── model_20240101_120000/
│   ├── best_model.pkl
│   ├── preprocessor.pkl
│   └── best_model_metadata.json
└── model_20240102_150000/
    ├── best_model.pkl
    ├── preprocessor.pkl
    └── best_model_metadata.json
```

Each model version includes:
- Trained model artifact
- Data preprocessor (scaler + encoder)
- Metadata (metrics, training samples, feature names)

## 📝 Logging

Logs are saved to `logs/churn_prediction.log` with:
- Training progress
- Data preprocessing steps
- Model evaluation metrics
- Prediction results
- Error messages and warnings

Adjust logging level in `config/config.yaml`:
```yaml
logging:
  level: 'INFO'  # DEBUG, INFO, WARNING, ERROR, CRITICAL
```

## 🔍 Hyperparameter Tuning

The system supports automatic hyperparameter optimization:

```yaml
model:
  hyperparameter_tuning:
    enabled: true
    method: 'randomized'  # 'grid' or 'randomized'
    cv_folds: 5
    n_iter: 20  # For randomized search
```

## 📚 Dataset Information

### Synthetic Data Generation

If no dataset is available, the system generates realistic synthetic customer data with:
- 7000+ customer records
- Realistic churn distribution (~26%)
- Correlated features mimicking real patterns
- Reproducible with random seed

### Your Own Data

To use your own dataset:
1. Place CSV file in `data/raw/`
2. Update `config/config.yaml` with file path
3. Ensure columns match expected feature names
4. Run `main.py`

## 🎓 Educational Value

This project demonstrates:

✅ **ML Engineering Best Practices**
- Modular, reusable code structure
- Configuration management
- Comprehensive error handling
- Logging and monitoring

✅ **Data Science Workflows**
- End-to-end pipeline
- Data preprocessing
- Feature engineering
- Model evaluation

✅ **Production Deployment**
- Web interface using Streamlit
- Model persistence and versioning
- Batch prediction capability
- Real-time single predictions

✅ **Code Quality**
- PEP8 compliance
- Type hints
- Docstrings
- Unit tests

## 🚨 Limitations & Future Enhancements

### Current Limitations
- Synthetic data for demo purposes
- Single-threaded inference
- In-memory data processing
- No database integration

### Planned Enhancements
- [ ] FastAPI backend for REST API
- [ ] PostgreSQL database integration
- [ ] Automated model retraining
- [ ] Advanced feature store
- [ ] Model explainability (SHAP values)
- [ ] Distributed inference
- [ ] Real-time monitoring dashboard
- [ ] A/B testing framework

## 📞 Support & Troubleshooting

### Model Not Found
```
Error: Model not found at models/best_model.pkl
Solution: Run python main.py to train the model first
```

### XGBoost Installation Issues
```
pip install xgboost
# Or set xgboost to optional in config
```

### Port Already in Use
```
streamlit run app/app.py --server.port 8502
```

## 📄 License

This project is provided as-is for educational and commercial purposes.

## 👤 Author

**ML Engineering Team**
- Production-ready template for customer churn prediction
- Best practices in modern ML systems
- Scalable architecture for real-world deployment

## 🙏 Acknowledgments

- Inspired by real-world telco customer churn datasets
- Built with sklearn, XGBoost, and Streamlit
- Follows ML development best practices

---

**Last Updated**: January 2024
**Version**: 1.0.0
