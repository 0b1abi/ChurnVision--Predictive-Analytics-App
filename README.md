This project is a Machine Learning–based Customer Churn Prediction system built using a Decision Tree Classifier.
It allows users to enter basic customer information in a Streamlit web app and predicts whether the customer is likely to churn (leave the service).
Data Loaded: customer_churn_data.csv
Preprocessing:
Selected 4 features (Age, Tenure, Charges, Gender) Encoded gender
Scaled numerical features using StandardScaler

Trained Model:Algorithm → Decision Tree Classifier

Saved Artifacts:dec_model.pkl (model)
scaler.pkl (scaler)

Deployment:
Built UI using Streamlit
Loaded model + scaler in app.py
Takes user inputs and predicts churn

The app loads:
dec_model.pkl → trained Decision Tree
scaler.pkl → used to scale new input values

User enters: Age,Tenure,Monthly Charges,Gender

The app preprocesses these inputs, scales them, and predicts:
“Yes” → Customer will likely churn
“No” → Customer is not likely to churn
