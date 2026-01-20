# Customer Churn Prediction for Subscription Services

A complete Python project that predicts customer churn for subscription-based services using machine learning. This project demonstrates the full ML pipeline including data preprocessing, model training, evaluation, and saving the trained model.

---

## 📌 Features
- Loads customer data (or generates sample dataset automatically)
- Data preprocessing using Label Encoding and Standard Scaling
- Trains a **Logistic Regression** model
- Evaluates the model using accuracy, confusion matrix, and classification report
- Saves the trained model and scaler using `joblib`
- Predicts churn for new customer data

---

## 📁 Project Structure
customer-churn-prediction/
│
├── ch.py # Main Python program
├── customer_churn.csv # Sample dataset (auto-generated)
├── churn_model.pkl # Saved trained model
├── scaler.pkl # Saved scaler
└── requirements.txt # Required Python libraries

markdown
Copy code

---

## 🧮 How It Works
1. **Data Loading**
   - Loads `customer_churn.csv` if available
   - Otherwise generates a synthetic dataset automatically

2. **Data Preprocessing**
   - Converts categorical columns to numeric using Label Encoding
   - Scales features using Standard Scaler

3. **Model Training**
   - Uses Logistic Regression
   - Splits data into training and testing sets

4. **Model Evaluation**
   - Calculates accuracy
   - Displays confusion matrix and classification report

5. **Model Saving**
   - Saves trained model and scaler using `joblib`

---

## 🚀 How to Run the Program

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
2. Install required libraries
bash
Copy code
pip install -r requirements.txt
3. Run the Python script
bash
Copy code
python ch.py
📝 Sample Output
yaml
Copy code
Dataset not found. Creating sample dataset...
Sample dataset created as customer_churn.csv

Dataset Preview:
   gender  SeniorCitizen Partner Dependents  tenure  MonthlyCharges  TotalCharges  Churn
0       0              0      1          1      52       84.44        4206.68      1
1       0              0      0          0      39       28.93        1810.79      1
...

Accuracy: 0.51

Confusion Matrix:
 [[45 55]
 [47 53]]

Classification Report:
               precision    recall  f1-score   support
           0       0.49      0.45      0.47       100
           1       0.49      0.53      0.51       100
    accuracy                           0.49       200
   macro avg       0.49      0.49      0.49       200
weighted avg       0.49      0.49      0.49       200

Model and scaler saved

Sample Customer Prediction: Not Churn
🧠 Model Used
Logistic Regression

🛠️ Technologies Used
Python 3

pandas

numpy

scikit-learn

joblib

🤝 Contributions
Pull requests are welcome.
If you want to improve the project by adding:

Real dataset support (Telco Customer Churn)

Feature engineering

More ML models (Random Forest, XGBoost, SVM)

Web app using Streamlit or Flask
feel free to contribute!

📌 Author
Kishore
