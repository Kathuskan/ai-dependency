import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import os
import joblib

# Dynamically set absolute paths to avoid directory errors
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
raw_data_path = os.path.join(BASE_DIR, 'data', 'raw', 'ai_companion_dependency_dataset.csv')
processed_dir = os.path.join(BASE_DIR, 'data', 'processed')

# 1. Ingest the raw data
try:
    df = pd.read_csv(raw_data_path)
except FileNotFoundError:
    print(f"Error: Could not find file at {raw_data_path}")
    exit()

# 2. Inspect the baseline shape
print(f"Total Rows: {df.shape[0]}")
print(f"Total Columns: {df.shape[1]}")

# 3. View the first 5 rows (changed from display to print for script compatibility)
print(df.head())

# 1. Target Variable Distribution
print("\nTarget Variable Distribution (dependency_risk_label):")
print(df['dependency_risk_label'].value_counts(normalize=True) * 100)

# 2. Isolate numeric columns for correlation
numeric_df = df.select_dtypes(include=[np.number])

# 3. Calculate Pearson Correlation (Linear relationships)
corr_matrix = numeric_df.corr(method='pearson')

# 4. Draw the Heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Pearson Correlation Matrix: AI Companion Features', fontsize=14)
plt.tight_layout()
plt.show()

# 1. Drop useless identifiers and highly collinear features
df_clean = df.drop(columns=['user_id', 'screen_time_total_hours'], errors='ignore')

# 2. Feature Engineering: Composite Psychological Index
distress_cols = ['loneliness_score', 'anxiety_score', 'depression_score', 'stress_score']
df_clean['psychological_distress_index'] = df_clean[distress_cols].mean(axis=1)

print("\nStep 1 Complete: Multicollinearity addressed and new index engineered.")

# 1. Target Variable Mapping (Multi-class)
target_mapping = {'Low': 0, 'Moderate': 1, 'High': 2}
df_clean['dependency_risk_label'] = df_clean['dependency_risk_label'].map(target_mapping)

# 2. Ordinal Encoding for Education and Income
edu_mapping = {'High School': 0, 'Undergraduate': 1, 'Graduate': 2, 'Postgraduate': 3}
income_mapping = {'Low': 0, 'Lower-Middle': 1, 'Middle': 2, 'Upper-Middle': 3, 'High': 4}

df_clean['education_level'] = df_clean['education_level'].map(edu_mapping)
df_clean['income_level'] = df_clean['income_level'].map(income_mapping)

# 3. Nominal One-Hot Encoding
df_clean = pd.get_dummies(df_clean, drop_first=True)

print(f"Step 2 Complete: All categorical text converted to numeric. New shape: {df_clean.shape}")

# Identify all numerical columns (excluding our encoded target variable)
num_cols = [
    'age', 'daily_ai_chat_hours', 'human_social_interaction_hours', 
    'social_media_hours_daily', 'number_of_close_friends', 
    'loneliness_score', 'emotional_attachment_score', 'real_relationship_satisfaction', 
    'sleep_hours', 'sleep_quality_score', 'exercise_hours_weekly', 
    'anxiety_score', 'depression_score', 'stress_score', 'self_esteem_score',
    'psychological_distress_index'
]

# Apply Standard Scaling
scaler = StandardScaler()
df_clean[num_cols] = scaler.fit_transform(df_clean[num_cols])

print("Step 3 Complete: Continuous features standardized.")

# Ensure the processed directory exists
os.makedirs(processed_dir, exist_ok=True)

# Save to CSV
processed_data_path = os.path.join(processed_dir, 'cleaned_encoded_dataset.csv')
df_clean.to_csv(processed_data_path, index=False)

print(f"Phase 2 Complete! Cleaned dataset safely stored at: {processed_data_path}")