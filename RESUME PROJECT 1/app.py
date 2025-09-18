from flask import Flask, render_template, request
import pickle
import numpy as np
print("✅ app.py is running...")   # <--- add this line

app = Flask(__name__)

# Load trained model
model = pickle.load(open("autism_model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    age = int(request.form['age'])
    social = int(request.form['social'])
    communication = int(request.form['communication'])

    features = np.array([[age, social, communication]])
    prediction = model.predict(features)[0]

    result = "Autistic" if prediction == 1 else "Not Autistic"

    return render_template('index.html', prediction_text=f"Prediction: {result}")

if __name__ == '__main__':
    app.run(debug=True, port=5001)

