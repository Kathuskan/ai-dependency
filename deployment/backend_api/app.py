from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import os
import traceback
import shap

app = Flask(__name__)
# Enable CORS so your React frontend can communicate with this API
CORS(app) 

# Dynamically set absolute paths to avoid terminal directory errors
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
models_dir = os.path.join(BASE_DIR, 'models')

# Load the trained model, the scaler, and the exact column architecture
try:
    model = joblib.load(os.path.join(models_dir, 'dependency_classifier.pkl'))
    scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
    expected_columns = joblib.load(os.path.join(models_dir, 'model_columns.pkl'))
    
    # Initialize the SHAP TreeExplainer safely after model is loaded
    explainer = shap.TreeExplainer(model)
    
    print("Model, Scaler, Column Architecture, and SHAP Explainer loaded successfully.")
except Exception as e:
    print(f"Error loading model dependencies: {e}")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        input_df = pd.DataFrame([data])
        
        # 1. Ensure columns match
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[expected_columns]
        
        # 2. Define numerical columns and scale them
        num_cols = [
            'age', 'daily_ai_chat_hours', 'human_social_interaction_hours', 
            'social_media_hours_daily', 'number_of_close_friends', 
            'loneliness_score', 'emotional_attachment_score', 'real_relationship_satisfaction', 
            'sleep_hours', 'sleep_quality_score', 'exercise_hours_weekly', 
            'anxiety_score', 'depression_score', 'stress_score', 'self_esteem_score',
            'psychological_distress_index'
        ]
        input_df_scaled = input_df.copy()
        input_df_scaled[num_cols] = scaler.transform(input_df[num_cols])
        
        # 3. Predict Risk Level
        prediction = model.predict(input_df_scaled)
        risk_labels = {0: 'Low', 1: 'Moderate', 2: 'High'}
        result = risk_labels[prediction[0]]
        
        # 4. Generate SHAP Explanations
        shap_values = explainer.shap_values(input_df_scaled)
        
        # For multi-class models, shap_values is a list of arrays (one per class)
        # We target the specific class predicted
        predicted_class = prediction[0]
        class_shap_values = shap_values[predicted_class][0]
        
        # Map feature names to their respective SHAP impact values
        feature_impacts = dict(zip(expected_columns, class_shap_values))
        
        # Sort features by absolute impact to find the top drivers pushing the score
        sorted_features = sorted(feature_impacts.items(), key=lambda x: abs(x[1]), reverse=True)
        
        # Grab the top 3 contributing factors for the explanation
        top_factors = []
        for feat, val in sorted_features[:3]:
            direction = "elevated" if val > 0 else "reduced"
            clean_name = feat.replace('_', ' ')
            top_factors.append(f"Your {clean_name} significantly {direction} your risk score.")

        return jsonify({
            'risk_level': result, 
            'top_factors': top_factors,
            'status': 'success'
        })
        
    except Exception as e:
        print(traceback.format_exc())
        return jsonify({'error': str(e), 'status': 'failed'}), 400    
    
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'API is running!'})

if __name__ == '__main__':
    # Run the server on port 5001
    app.run(debug=True, host='0.0.0.0', port=5001)