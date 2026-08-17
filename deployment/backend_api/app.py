from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import traceback

app = Flask(__name__)
# Enable CORS so your React frontend can communicate with this API
CORS(app) 

# Load your trained model
# Adjust the path if your directory structure is slightly different
try:
    model = joblib.load('../../models/dependency_classifier.pkl')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")

# deployment/backend_api/app.py (Replace the /predict block with this)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        input_df = pd.DataFrame([data])
        
        # The exact 48 columns the Random Forest model was trained on, in order
        expected_columns = [
            'age', 'education_level', 'income_level', 'daily_ai_chat_hours', 
            'human_social_interaction_hours', 'social_media_hours_daily', 
            'screen_time_total_hours', 'number_of_close_friends', 'loneliness_score', 
            'emotional_attachment_score', 'real_relationship_satisfaction', 'sleep_hours', 
            'sleep_quality_score', 'exercise_hours_weekly', 'anxiety_score', 
            'depression_score', 'stress_score', 'self_esteem_score', 'gender_Male', 
            'gender_Non-binary', 'gender_Prefer not to say', 
            'occupation_status_Employed Part-Time', 'occupation_status_Freelancer', 
            'occupation_status_Student', 'occupation_status_Unemployed', 
            'relationship_status_In a Relationship', 'relationship_status_Married', 
            'relationship_status_Single', 'living_situation_With Family', 
            'living_situation_With Partner', 'living_situation_With Roommates', 
            'country_region_Asia', 'country_region_Europe', 'country_region_North America', 
            'country_region_Oceania', 'country_region_South America', 
            'ai_chatbot_platform_ChatGPT', 'ai_chatbot_platform_Claude', 
            'ai_chatbot_platform_Other/Multiple', 'ai_chatbot_platform_Replika', 
            'primary_use_case_Entertainment', 'primary_use_case_Learning', 
            'primary_use_case_Productivity/Work', 'primary_use_case_Therapy-Substitute', 
            'prefers_ai_over_humans_Yes', 'academic_or_work_performance_change_Improved', 
            'academic_or_work_performance_change_Same', 'therapy_attendance_Yes'
        ]
        
        # Ensure the incoming dataframe has all the expected columns, filled with 0 if missing
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0
                
        # Reorder the dataframe to match the model's training order exactly
        input_df = input_df[expected_columns]
        
        # Make the prediction
        prediction = model.predict(input_df)
        
        risk_labels = {0: 'Low', 1: 'Moderate', 2: 'High'}
        result = risk_labels[prediction[0]]
        
        return jsonify({'risk_level': result, 'status': 'success'})
        
    except Exception as e:
        print(traceback.format_exc())
        return jsonify({'error': str(e), 'status': 'failed'}), 400

    
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'API is running!'})

if __name__ == '__main__':
    # Run the server on port 5000
    app.run(debug=True, host='0.0.0.0', port=5001)