# Heart Disease Prediction Model

This project implements a Logistic Regression model for predicting heart disease based on patient characteristics. The model is based on the UCI Heart Disease dataset and achieves approximately 81% accuracy.

## Features

- **Logistic Regression Model**: Trained on the UCI Heart Disease dataset
- **Interactive Streamlit App**: User-friendly interface for predictions
- **Model Persistence**: Save and load trained models
- **Feature Importance Analysis**: Understand which features contribute most to predictions
- **Data Visualization**: Interactive charts and analysis

## Files Structure

```
├── heart_disease_model.py    # Core model implementation
├── streamlit_app.py          # Streamlit web application
├── requirements.txt          # Python dependencies
├── README.md                # This file
└── heart.csv                # Dataset (you need to provide this)
```

## Installation

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset**:
   - You need to have `heart.csv` in the project directory
   - The dataset should contain the following columns:
     - age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target

## Usage

### Option 1: Run the Streamlit App (Recommended)

```bash
streamlit run streamlit_app.py
```

This will open a web interface with three pages:
- **Prediction**: Enter patient data and get predictions
- **Model Information**: View model performance and details
- **Data Analysis**: Explore the dataset and visualizations

### Option 2: Use the Python Model Directly

```bash
python heart_disease_model.py
```

This will:
- Train the model on the heart.csv dataset
- Save the trained model and scaler
- Display model performance metrics
- Show feature importance

### Option 3: Use the Model in Your Code

```python
from heart_disease_model import HeartDiseaseModel

# Initialize and train the model
model = HeartDiseaseModel()
df = model.load_data('heart.csv')
X, y = model.prepare_data(df)
results = model.train_model(X, y)

# Make predictions
patient_features = [54, 1, 0, 122, 286, 0, 0, 116, 1, 3.2, 1, 2, 2]
prediction = model.predict(patient_features)
print(f"Has heart disease: {prediction['has_disease']}")
print(f"Confidence: {prediction['confidence']:.2%}")
```

## Model Features

The model uses the following 13 features:

1. **Age**: Patient's age in years
2. **Sex**: 0 = Female, 1 = Male
3. **Chest Pain Type**: 0-3 (Typical angina, Atypical angina, Non-anginal pain, Asymptomatic)
4. **Resting Blood Pressure**: mm Hg
5. **Serum Cholesterol**: mg/dl
6. **Fasting Blood Sugar**: 0 = ≤120 mg/dl, 1 = >120 mg/dl
7. **Resting ECG Results**: 0-2 (Normal, ST-T wave abnormality, Left ventricular hypertrophy)
8. **Maximum Heart Rate**: Achieved during exercise
9. **Exercise Induced Angina**: 0 = No, 1 = Yes
10. **ST Depression**: Exercise vs rest
11. **Slope of Peak Exercise ST**: 0-2 (Upsloping, Flat, Downsloping)
12. **Number of Major Vessels**: 0-3
13. **Thalassemia**: 1-3 (Normal, Fixed defect, Reversible defect)

## Model Performance

- **Accuracy**: ~81%
- **Precision**: ~82%
- **Recall**: ~84%
- **F1-Score**: ~83%

## Deployment

### Local Deployment
The Streamlit app can be run locally using:
```bash
streamlit run streamlit_app.py
```

### Cloud Deployment
You can deploy this app to platforms like:
- **Streamlit Cloud**: Upload to GitHub and connect to Streamlit Cloud
- **Heroku**: Use the requirements.txt for deployment
- **AWS/GCP**: Deploy as a containerized application

## Dataset Information

The model is trained on the UCI Heart Disease dataset, which contains:
- 303 patient records
- 13 features + 1 target variable
- Binary classification: 0 = No heart disease, 1 = Heart disease present

## Contributing

Feel free to contribute by:
- Improving the model performance
- Adding new features to the Streamlit app
- Enhancing the visualization capabilities
- Adding more evaluation metrics

## License

This project is open source and available under the MIT License.

## Acknowledgments

- UCI Machine Learning Repository for the Heart Disease dataset
- Streamlit for the web framework
- Scikit-learn for the machine learning algorithms 