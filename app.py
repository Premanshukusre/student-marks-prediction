import os
from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load the trained machine learning model
# We use joblib as specified to load the Linear Regression model
MODEL_PATH = 'model.pkl'

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        model = None
        print(f"Warning: {MODEL_PATH} not found. Please place the model in the root directory.")
except Exception as e:
    model = None
    print(f"Error loading model: {e}")

@app.route('/', methods=['GET'])
def home():
    """Render the home page with the prediction form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle form submission, process input, and return predictions."""
    if model is None:
        return render_template('index.html', error="Model not loaded. Please ensure model.pkl exists in the project root.")

    try:
        # 1. Get user input from the form
        study_hours_input = request.form.get('study_hours')
        
        # 2. Basic error handling for empty or invalid inputs
        if not study_hours_input:
            return render_template('index.html', error="Please enter the number of study hours.")
            
        study_hours = float(study_hours_input)
        
        if study_hours < 0 or study_hours > 24:
            return render_template('index.html', error="Study hours must be between 0 and 24.")

        # 3. Convert user input into numpy array format (Model expects 12 features!)
        # The model.pkl expects 12 features, but we only have 1 input from the user.
        # We will pad the remaining 11 features with 0.0 to prevent a ValueError.
        features = np.array([[study_hours] + [0.0] * 11])
        
        # 4. Use model.predict() to generate prediction
        prediction = model.predict(features)
        
        # 5. Extract and format the result
        predicted_marks = round(float(prediction[0]), 2)
        
        # Optional: constrain marks to logical bounds (e.g., 0 to 100)
        predicted_marks = max(0.0, min(100.0, predicted_marks))
        
        # 6. Return predicted marks to the webpage
        return render_template(
            'index.html', 
            prediction_text=f'Predicted Marks: {predicted_marks}', 
            study_hours=study_hours
        )
        
    except ValueError as ve:
        # Capture the exact ValueError for debugging
        return render_template('index.html', error=f"ValueError: {str(ve)}. This might be because the model expects a different input shape or format.")
    except Exception as e:
        return render_template('index.html', error=f"An error occurred during prediction: {str(e)}")

if __name__ == '__main__':
    # Start the Flask development server
    app.run(debug=True)
