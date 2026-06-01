from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load scaler and model
scaler = pickle.load(open('Model/standardScalar.pkl', 'rb'))
model = pickle.load(open('Model/modelForPrediction.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('home.html')


@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():

    if request.method == 'POST':

        Pregnancies = int(request.form['Pregnancies'])
        Glucose = int(request.form['Glucose'])
        BloodPressure = int(request.form['BloodPressure'])
        SkinThickness = int(request.form['SkinThickness'])
        Insulin = int(request.form['Insulin'])
        BMI = float(request.form['BMI'])
        DiabetesPedigreeFunction = float(
            request.form['DiabetesPedigreeFunction']
        )
        Age = int(request.form['Age'])

        data = np.array([[
            Pregnancies,
            Glucose,
            BloodPressure,
            SkinThickness,
            Insulin,
            BMI,
            DiabetesPedigreeFunction,
            Age
        ]])

        new_data = scaler.transform(data)
        prediction = model.predict(new_data)

        if prediction[0] == 1:
            result = "Diabetic"
        else:
            result = "Not Diabetic"

        return render_template(
            'single_prediction.html',
            prediction_text=result
        )

    return render_template('single_prediction.html')


if __name__ == '__main__':
    app.run(debug=True)