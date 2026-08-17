import pandas as pd
from sklearn.preprocessing import StandardScaler

# 1. Data Acquisition
# Ensure your CSV is located in the correct relative path
try:
    df = pd.read_csv('../data/raw/ai_companion_dependency_dataset.csv')
    print("Data loaded successfully.")
except FileNotFoundError:
    print("Error: Please check the file path to ai_companion_dependency_dataset.csv")

if 'user_id' in df.columns:
    df.drop('user_id', axis=1, inplace=True)

# 2. Target Variable Encoding (Multi-class)
target_mapping = {'Low': 0, 'Moderate': 1, 'High': 2}
df['dependency_risk_label'] = df['dependency_risk_label'].map(target_mapping)

# 3. Ordinal Encoding
edu_mapping = {
    'High School': 0, 
    'Undergraduate': 1, 
    'Graduate': 2, 
    'Postgraduate': 3
}
df['education_level'] = df['education_level'].map(edu_mapping)

income_mapping = {
    'Low': 0, 
    'Lower-Middle': 1, 
    'Middle': 2, 
    'Upper-Middle': 3, 
    'High': 4
}
df['income_level'] = df['income_level'].map(income_mapping)

# 4. Nominal One-Hot Encoding
nominal_cols = [
    'gender', 'occupation_status', 'relationship_status', 'living_situation', 
    'country_region', 'ai_chatbot_platform', 'primary_use_case', 
    'prefers_ai_over_humans', 'academic_or_work_performance_change', 'therapy_attendance'
]
df = pd.get_dummies(df, columns=nominal_cols, drop_first=True)

# 5. Feature Scaling
num_cols = [
    'age', 'daily_ai_chat_hours', 'human_social_interaction_hours', 
    'social_media_hours_daily', 'screen_time_total_hours', 'number_of_close_friends', 
    'loneliness_score', 'emotional_attachment_score', 'real_relationship_satisfaction', 
    'sleep_hours', 'sleep_quality_score', 'exercise_hours_weekly', 
    'anxiety_score', 'depression_score', 'stress_score', 'self_esteem_score'
]

scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# 6. Save the processed data for the next phase
# Ensure the processed directory exists
import os
os.makedirs('../data/processed', exist_ok=True)
df.to_csv('../data/processed/cleaned_encoded_dataset.csv', index=False)

print(f"Preprocessing complete. Final dataset shape: {df.shape}")
print("Cleaned dataset saved to '../data/processed/cleaned_encoded_dataset.csv'")