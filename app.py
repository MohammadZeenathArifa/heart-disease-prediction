from flask import Flask, render_template, request, redirect, url_for
import joblib
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model = joblib.load('heart_disease_model.pkl')

@app.route('/')
def start():
    """
    Render the starting page with a welcome image and Next button.
    """
    return render_template('start.html')


@app.route('/index')
def index():
    """
    Render the form for user input.
    """
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle form submission and predict the outcome.
    """
    if request.method == 'POST':
        try:
            # Collect data from form
            features = [
            float(request.form['age']),
            float(request.form['sex']),
            float(request.form['cp']),
            float(request.form['trestbps']),
            float(request.form['chol']),
            float(request.form['fbs']),
            float(request.form['restecg']),
            float(request.form['thalach']),
            float(request.form['exang']),
            float(request.form['oldpeak']),
            float(request.form['slope']),
            float(request.form['ca']),      # New feature
            float(request.form['thal']),
        ]
            # Reshape the features for prediction
            features = np.array(features).reshape(1, -1)

            # Make prediction
            prediction = model.predict(features)

            # Interpret prediction
            result = "You may have Heart Disease " if prediction[0] == 1 else "Your Heart is Healthy"

            # Render the result page
            return render_template('result.html', prediction=result)
        except Exception as e:
            return f"An error occurred: {e}"

if __name__ == '__main__':
    # Run the Flask app
    app.run(debug=True)
