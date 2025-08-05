import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import os

class HeartDiseaseModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def load_data(self, file_path='heart.csv'):
        """Load the heart disease dataset"""
        try:
            df = pd.read_csv(file_path)
            return df
        except FileNotFoundError:
            print(f"Error: {file_path} not found. Please ensure the file is in the current directory.")
            return None
    
    def prepare_data(self, df):
        """Prepare features and target"""
        X = df.drop('target', axis=1)
        y = df['target']
        self.feature_names = X.columns.tolist()
        return X, y
    
    def train_model(self, X, y, test_size=0.3, random_state=42):
        """Train the logistic regression model"""
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale the features
        scaled_X_train = self.scaler.fit_transform(X_train)
        scaled_X_test = self.scaler.transform(X_test)
        
        # Train the model
        self.model = LogisticRegression(random_state=random_state)
        self.model.fit(scaled_X_train, y_train)
        
        # Make predictions
        y_pred = self.model.predict(scaled_X_test)
        y_pred_proba = self.model.predict_proba(scaled_X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)
        class_report = classification_report(y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'confusion_matrix': conf_matrix,
            'classification_report': class_report,
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
    
    def predict(self, features):
        """Make prediction for a single patient"""
        if self.model is None:
            raise ValueError("Model not trained. Please train the model first.")
        
        # Ensure features are in the correct format
        if isinstance(features, list):
            features = np.array(features).reshape(1, -1)
        elif isinstance(features, np.ndarray):
            features = features.reshape(1, -1)
        
        # Scale the features
        features_scaled = self.scaler.transform(features)
        
        # Make prediction
        prediction = self.model.predict(features_scaled)[0]
        probability = self.model.predict_proba(features_scaled)[0]
        
        return {
            'prediction': prediction,
            'probability': probability,
            'has_disease': bool(prediction),
            'confidence': probability[prediction]
        }
    
    def get_feature_importance(self):
        """Get feature importance (coefficients)"""
        if self.model is None:
            raise ValueError("Model not trained. Please train the model first.")
        
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': self.model.coef_[0]
        })
        return feature_importance.sort_values('coefficient', key=abs, ascending=False)
    
    def save_model(self, model_path='heart_disease_model.joblib', scaler_path='scaler.joblib'):
        """Save the trained model and scaler"""
        if self.model is None:
            raise ValueError("Model not trained. Please train the model first.")
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        print(f"Model saved to {model_path}")
        print(f"Scaler saved to {scaler_path}")
    
    def load_model(self, model_path='heart_disease_model.joblib', scaler_path='scaler.joblib'):
        """Load a trained model and scaler"""
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            print("Model and scaler loaded successfully")
        else:
            print("Model files not found. Please train the model first.")

def main():
    """Main function to train and save the model"""
    # Initialize the model
    heart_model = HeartDiseaseModel()
    
    # Load data
    df = heart_model.load_data()
    if df is None:
        return
    
    # Prepare data
    X, y = heart_model.prepare_data(df)
    
    # Train model
    results = heart_model.train_model(X, y)
    
    # Print results
    print(f"Model Accuracy: {results['accuracy']:.3f}")
    print("\nClassification Report:")
    print(results['classification_report'])
    
    # Save the model
    heart_model.save_model()
    
    # Test prediction with the example patient
    patient_features = [54., 1., 0., 122., 286., 0., 0., 116., 1., 3.2, 1., 2., 2.]
    prediction_result = heart_model.predict(patient_features)
    
    print(f"\nTest Prediction:")
    print(f"Has Heart Disease: {prediction_result['has_disease']}")
    print(f"Confidence: {prediction_result['confidence']:.2%}")
    
    # Show feature importance
    print("\nFeature Importance:")
    print(heart_model.get_feature_importance())

if __name__ == "__main__":
    main() 