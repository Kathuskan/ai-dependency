import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Dynamically set absolute paths to avoid directory errors from the terminal
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
processed_data_path = os.path.join(BASE_DIR, 'data', 'processed', 'cleaned_encoded_dataset.csv')
models_dir = os.path.join(BASE_DIR, 'models')

# 1. Load the processed dataset
try:
    df = pd.read_csv(processed_data_path)
except FileNotFoundError:
    print(f"Error: Could not find file at {processed_data_path}. Run preprocess.py first!")
    exit()

# 2. Separate the Features (X) from the Target (y)
X = df.drop('dependency_risk_label', axis=1)
y = df['dependency_risk_label']

# 3. Split the data (80% for training, 20% for testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}\n")

# Initialize and train the Logistic Regression model
log_model = LogisticRegression(multi_class='multinomial', max_iter=1000, class_weight='balanced', random_state=42)
log_model.fit(X_train, y_train)

# Test it on the 20% unseen data
log_preds = log_model.predict(X_test)

print("--- Logistic Regression Results ---")
print(f"Accuracy: {accuracy_score(y_test, log_preds):.4f}")
print(classification_report(y_test, log_preds, target_names=['Low', 'Moderate', 'High']))

# Initialize and train the Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf_model.fit(X_train, y_train)

# Test it on the 20% unseen data
rf_preds = rf_model.predict(X_test)

print("--- Random Forest Results ---")
print(f"Accuracy: {accuracy_score(y_test, rf_preds):.4f}")
print(classification_report(y_test, rf_preds, target_names=['Low', 'Moderate', 'High']))

# Ensure the models directory exists
os.makedirs(models_dir, exist_ok=True)

# Save the winning model
joblib.dump(rf_model, os.path.join(models_dir, 'dependency_classifier.pkl'))

# Save the exact list of columns so the web app knows how to format user input
joblib.dump(list(X.columns), os.path.join(models_dir, 'model_columns.pkl'))

print("\nPhase 3 Complete! Winning model and architecture saved to the /models directory.")