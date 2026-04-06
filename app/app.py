"""
Streamlit web application for customer churn prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_config, load_model, load_preprocessor, setup_logging
from src.predict import ChurnPredictor

# Setup logging
setup_logging()

# Page config
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .high-risk {
        color: #ff4444;
        font-weight: bold;
    }
    .medium-risk {
        color: #ff9500;
        font-weight: bold;
    }
    .low-risk {
        color: #00cc00;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Load configuration and models
@st.cache_resource
def load_assets():
    """Load configuration, model, and preprocessor."""
    config = load_config('config/config.yaml')
    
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
    
    # Check if model exists
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}. Please run main.py first to train the model.")
        st.stop()
    
    model = load_model(model_path)
    preprocessor = load_preprocessor(preprocessor_path)
    
    return config, model, preprocessor


def main():
    """Main Streamlit app."""
    
    # Load assets
    config, model, preprocessor = load_assets()
    
    # Initialize predictor
    predictor = ChurnPredictor(model, preprocessor)
    
    # Sidebar
    st.sidebar.title("🎯 Navigation")
    page = st.sidebar.radio(
        "Select a page:",
        ["🏠 Home", "👤 Single Prediction", "📊 Batch Prediction", "📈 Analytics"]
    )
    
    # Header
    st.markdown("# 📊 Customer Churn Prediction System")
    st.markdown("---")
    
    if page == "🏠 Home":
        show_home()
    
    elif page == "👤 Single Prediction":
        show_single_prediction(predictor)
    
    elif page == "📊 Batch Prediction":
        show_batch_prediction(predictor)
    
    elif page == "📈 Analytics":
        show_analytics()


def show_home():
    """Display home page."""
    st.markdown("""
    ## Welcome to the Customer Churn Prediction System! 👋
    
    This application uses machine learning to predict which customers are likely to churn 
    (cancel their subscription) and helps you take proactive retention measures.
    
    ### Features:
    
    ✨ **Single Customer Prediction**
    - Predict churn for an individual customer
    - Get detailed risk factors and explanations
    - View confidence scores
    
    📊 **Batch Predictions**
    - Upload CSV files with multiple customers
    - Get predictions for all customers at once
    - Download results for further analysis
    
    📈 **Analytics Dashboard**
    - View model performance metrics
    - Analyze prediction distributions
    - Explore risk segments
    
    ### How It Works:
    
    1. **Data Input**: Provide customer details (tenure, charges, contract type, etc.)
    2. **Feature Processing**: Data is automatically preprocessed and scaled
    3. **Prediction**: ML model predicts churn probability
    4. **Output**: Get churn prediction and risk level with explanations
    
    ### Model Information:
    - **Model Type**: Random Forest Classifier
    - **Features**: 20+ customer attributes
    - **Accuracy**: High precision and recall
    """)
    
    # Display sample data structure
    st.markdown("### Sample Customer Data:")
    
    sample_data = {
        'customerID': 'cust_00001',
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
    
    st.json(sample_data)


def show_single_prediction(predictor: ChurnPredictor):
    """Display single prediction page."""
    st.markdown("## 👤 Single Customer Prediction")
    st.markdown("---")
    
    # Create input columns
    col1, col2 = st.columns(2)
    
    customer_data = {}
    
    with col1:
        st.markdown("### Customer Demographics")
        customer_data['gender'] = st.selectbox('Gender', ['Male', 'Female'])
        customer_data['SeniorCitizen'] = st.selectbox('Senior Citizen', [0, 1])
        customer_data['Partner'] = st.selectbox('Partner', ['Yes', 'No'])
        customer_data['Dependents'] = st.selectbox('Dependents', ['Yes', 'No'])
        
        st.markdown("### Service Info")
        customer_data['PhoneService'] = st.selectbox('Phone Service', ['Yes', 'No'])
        customer_data['MultipleLines'] = st.selectbox('Multiple Lines', ['No', 'Yes', 'No phone service'])
        customer_data['InternetService'] = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
    
    with col2:
        st.markdown("### Subscription Details")
        customer_data['tenure'] = st.slider('Tenure (months)', 0, 72, 12)
        customer_data['Contract'] = st.selectbox('Contract Type', ['Month-to-month', 'One year', 'Two year'])
        customer_data['MonthlyCharges'] = st.number_input('Monthly Charges ($)', 0.0, 150.0, 65.0)
        customer_data['TotalCharges'] = st.number_input('Total Charges ($)', 0.0, 10000.0, 1000.0)
        
        st.markdown("### Additional Services")
        customer_data['PaperlessBilling'] = st.selectbox('Paperless Billing', ['Yes', 'No'])
        customer_data['PaymentMethod'] = st.selectbox(
            'Payment Method',
            ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']
        )
    
    # Add additional features
    with col1:
        st.markdown("### Online Services")
        customer_data['OnlineSecurity'] = st.selectbox('Online Security', ['No', 'Yes', 'No internet service'])
        customer_data['OnlineBackup'] = st.selectbox('Online Backup', ['No', 'Yes', 'No internet service'])
    
    with col2:
        st.markdown("### Protection & Support")
        customer_data['DeviceProtection'] = st.selectbox('Device Protection', ['No', 'Yes', 'No internet service'])
        customer_data['TechSupport'] = st.selectbox('Tech Support', ['No', 'Yes', 'No internet service'])
        customer_data['StreamingTV'] = st.selectbox('Streaming TV', ['No', 'Yes', 'No internet service'])
        customer_data['StreamingMovies'] = st.selectbox('Streaming Movies', ['No', 'Yes', 'No internet service'])
    
    # Prediction
    if st.button('🔮 Predict Churn', use_container_width=True, type='primary'):
        try:
            prediction = predictor.predict_single(customer_data)
            explanation = predictor.explain_prediction(customer_data)
            
            # Display results
            st.markdown("---")
            st.markdown("## 📊 Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                churn_label = prediction['churn_label']
                if churn_label == 'Churn':
                    st.metric("Prediction", "🔴 CHURN", "High Risk")
                else:
                    st.metric("Prediction", "🟢 NO CHURN", "Low Risk")
            
            with col2:
                prob_pct = prediction['churn_probability'] * 100
                st.metric("Churn Probability", f"{prob_pct:.1f}%", "Confidence Score")
            
            with col3:
                confidence_pct = prediction['confidence'] * 100
                st.metric("Model Confidence", f"{confidence_pct:.1f}%", "Prediction Confidence")
            
            # Risk level
            risk_level = predictor.get_risk_level(prediction['churn_probability'])
            st.markdown(f"### Risk Level: <span class='{risk_level.lower()}-risk'>{risk_level}</span>", unsafe_allow_html=True)
            
            # Explanation
            st.markdown("### 💡 Prediction Explanation")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if explanation['high_risk_factors']:
                    st.warning("🚨 **High-Risk Factors:**")
                    for factor in explanation['high_risk_factors']:
                        st.write(f"• {factor}")
                else:
                    st.info("✅ No high-risk factors detected")
            
            with col2:
                if explanation['protective_factors']:
                    st.success("🛡️ **Protective Factors:**")
                    for factor in explanation['protective_factors']:
                        st.write(f"• {factor}")
                else:
                    st.info("No protective factors detected")
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")


def show_batch_prediction(predictor: ChurnPredictor):
    """Display batch prediction page."""
    st.markdown("## 📊 Batch Prediction")
    st.markdown("---")
    
    st.markdown("Upload a CSV file with customer data to make predictions for multiple customers.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            # Read uploaded file
            df = pd.read_csv(uploaded_file)
            
            st.markdown(f"### Uploaded Data ({len(df)} customers)")
            st.dataframe(df.head())
            
            # Make predictions
            if st.button('📈 Make Predictions', use_container_width=True, type='primary'):
                with st.spinner('Making predictions...'):
                    predictions = predictor.score_customers_for_retention(df)
                
                st.markdown("---")
                st.markdown("### 📊 Prediction Results")
                st.dataframe(predictions)
                
                # Summary statistics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    high_risk = (predictions['risk_level'] == 'High').sum()
                    st.metric("High Risk", high_risk)
                
                with col2:
                    medium_risk = (predictions['risk_level'] == 'Medium').sum()
                    st.metric("Medium Risk", medium_risk)
                
                with col3:
                    low_risk = (predictions['risk_level'] == 'Low').sum()
                    st.metric("Low Risk", low_risk)
                
                # Download results
                csv = predictions.to_csv(index=False)
                st.download_button(
                    label="📥 Download Predictions",
                    data=csv,
                    file_name="churn_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")


def show_analytics():
    """Display analytics page."""
    st.markdown("## 📈 Analytics Dashboard")
    st.markdown("---")
    
    st.info("""
    This section would display:
    - Model performance metrics
    - Feature importance charts
    - Prediction distribution analysis
    - Customer segmentation by risk
    
    To populate this section, run the training pipeline first.
    """)


if __name__ == "__main__":
    main()
