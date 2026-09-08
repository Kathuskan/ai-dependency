import React, { useState } from 'react';
import { fetchRiskLabel } from './apiService';

function App() {
  const [assessmentData, setAssessmentData] = useState(null); // Will hold both risk_level and top_factors
  const [isLoading, setIsLoading] = useState(false);
  
  // State to hold the user's input values
  const [formData, setFormData] = useState({
    age: 25,
    daily_ai_chat_hours: 0,
    loneliness_score: 5,
    education_level: 2 // Assuming 2 maps to 'Graduate'
  });

  // Handle changes to any form input
  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData(prevState => ({
      ...prevState,
      [name]: parseFloat(value) // Convert strings to numbers for the ML model
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setIsLoading(true);
    
    // The backend now returns { risk_level, top_factors, status }
    const result = await fetchRiskLabel(formData);
    setAssessmentData(result);
    setIsLoading(false);
  };

  const riskLevel = assessmentData?.risk_level;

  return (
    <div style={{ fontFamily: 'Times New Roman', padding: '40px', maxWidth: '600px', margin: '0 auto' }}>
      <h1 style={{ color: '#2c3e50', borderBottom: '2px solid #3498db', paddingBottom: '10px' }}>
        AI Dependency Assessment
      </h1>
      <p style={{ color: '#7f8c8d', marginBottom: '30px' }}>
        Please answer a few quick questions to receive your data-driven digital well-being assessment.
      </p>
      
      <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        
        {/* Age Input */}
        <div>
          <label style={{ fontWeight: 'bold', display: 'block', marginBottom: '5px' }}>Age:</label>
          <input 
            type="number" 
            name="age" 
            value={formData.age} 
            onChange={handleChange} 
            style={{ width: '100%', padding: '10px', borderRadius: '4px', border: '1px solid #bdc3c7' }}
          />
        </div>

        {/* Daily Chat Hours Input */}
        <div>
          <label style={{ fontWeight: 'bold', display: 'block', marginBottom: '5px' }}>Daily AI Chat Hours:</label>
          <input 
            type="number" 
            step="0.1"
            name="daily_ai_chat_hours" 
            value={formData.daily_ai_chat_hours} 
            onChange={handleChange} 
            style={{ width: '100%', padding: '10px', borderRadius: '4px', border: '1px solid #bdc3c7' }}
          />
        </div>

        {/* Loneliness Score Slider */}
        <div>
          <label style={{ fontWeight: 'bold', display: 'block', marginBottom: '5px' }}>
            Loneliness Score (1-10): {formData.loneliness_score}
          </label>
          <input 
            type="range" 
            min="1" max="10" 
            name="loneliness_score" 
            value={formData.loneliness_score} 
            onChange={handleChange} 
            style={{ width: '100%' }}
          />
        </div>
        
        <button 
          type="submit" 
          disabled={isLoading}
          style={{ 
            padding: '15px', 
            fontSize: '18px', 
            fontWeight: 'bold',
            backgroundColor: '#3498db', 
            color: 'white', 
            border: 'none', 
            borderRadius: '4px',
            cursor: 'pointer',
            marginTop: '10px'
          }}
        >
          {isLoading ? 'Analyzing Data with AI...' : 'Calculate Dependency Risk'}
        </button>
      </form>

      {/* Dynamic Results & Explainable AI Display */}
      {assessmentData && (
        <div style={{ 
          marginTop: '30px', 
          padding: '20px', 
          backgroundColor: riskLevel === 'High' ? '#fadbd8' : riskLevel === 'Moderate' ? '#fcf3cf' : '#e8f6f3', 
          borderLeft: `5px solid ${riskLevel === 'High' ? '#e74c3c' : riskLevel === 'Moderate' ? '#f1c40f' : '#1abc9c'}`,
          borderRadius: '4px'
        }}>
          <h2 style={{ margin: '0 0 10px 0', color: '#2c3e50' }}>Assessment Complete</h2>
          <p style={{ fontSize: '22px', margin: '0 0 15px 0' }}>
            Your Risk Level is: <strong>{riskLevel}</strong>
          </p>
          
          {/* Render SHAP Explanations */}
          <div style={{ marginTop: '15px', borderTop: '1px solid rgba(0,0,0,0.1)', paddingTop: '10px' }}>
            <h4 style={{ margin: '0 0 8px 0', color: '#34495e' }}>Key Contributing Factors (Powered by SHAP):</h4>
            <ul style={{ margin: 0, paddingLeft: '20px', color: '#2c3e50' }}>
              {assessmentData.top_factors.map((factor, index) => (
                <li key={index} style={{ marginBottom: '5px', fontSize: '15px' }}>{factor}</li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;