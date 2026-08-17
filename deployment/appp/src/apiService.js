// Be sure to change 5001 to 5000 if you used Option 2 earlier
const API_URL = 'http://localhost:5001/predict'; 

export const fetchRiskLabel = async (userAnswers) => {
  try {
    const response = await fetch(API_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(userAnswers),
    });

    if (response.ok) {
      const data = await response.json();
      return data.risk_level;
    } else {
      throw new Error('Failed to fetch prediction');
    }
  } catch (error) {
    console.error('Error connecting to the ML server:', error);
    return 'Error connecting to the server';
  }
};