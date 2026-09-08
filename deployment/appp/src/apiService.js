export async function fetchRiskLabel(formData) {
  try {
    const response = await fetch('http://127.0.0.1:5001/predict', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(formData),
    });
    const data = await response.json();
    return data; // Returns the full object containing { risk_level, top_factors, status }
  } catch (error) {
    console.error('Error communicating with Flask backend:', error);
    return { risk_level: 'Error', top_factors: ['Could not connect to server.'] };
  }
}