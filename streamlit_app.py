import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from heart_disease_model import HeartDiseaseModel
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# Title and description
st.title("❤️ Heart Disease Prediction Model")
st.markdown("""
This application uses a Logistic Regression model to predict the likelihood of heart disease based on patient characteristics.
The model was trained on the UCI Heart Disease dataset and achieves approximately 81% accuracy.
""")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Choose a page",
    ["Prediction", "Model Information", "Data Analysis"]
)

# Initialize the model
@st.cache_resource
def load_model():
    """Load the trained model"""
    model = HeartDiseaseModel()
    
    # Check if model files exist
    if os.path.exists('heart_disease_model.joblib') and os.path.exists('scaler.joblib'):
        model.load_model()
        return model
    else:
        # Train the model if files don't exist
        st.info("Training model for the first time...")
        df = model.load_data('heart.csv')
        if df is not None:
            X, y = model.prepare_data(df)
            results = model.train_model(X, y)
            model.save_model()
            return model
        else:
            st.error("Could not load heart.csv file. Please ensure it's in the current directory.")
            return None

# Load the model
model = load_model()

if page == "Prediction":
    st.header("🔍 Heart Disease Prediction")
    
    if model is None:
        st.error("Model not available. Please check if heart.csv file is present.")
    else:
        st.markdown("""
        Enter the patient's information below to get a prediction.
        All fields are required.
        """)
        
        # Create two columns for input
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Patient Information")
            age = st.number_input("Age", min_value=20, max_value=100, value=54)
            sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
            cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3], 
                            format_func=lambda x: ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"][x])
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=90, max_value=200, value=122)
            chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=286)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1], 
                             format_func=lambda x: "No" if x == 0 else "Yes")
            
        with col2:
            st.subheader("Medical Test Results")
            restecg = st.selectbox("Resting ECG Results", [0, 1, 2],
                                 format_func=lambda x: ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"][x])
            thalach = st.number_input("Maximum Heart Rate Achieved", min_value=70, max_value=202, value=116)
            exang = st.selectbox("Exercise Induced Angina", [0, 1], 
                               format_func=lambda x: "No" if x == 0 else "Yes")
            oldpeak = st.number_input("ST Depression (Exercise vs Rest)", min_value=0.0, max_value=6.0, value=3.2, step=0.1)
            slope = st.selectbox("Slope of Peak Exercise ST Segment", [0, 1, 2],
                               format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x])
            ca = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
            thal = st.selectbox("Thalassemia", [1, 2, 3], 
                              format_func=lambda x: ["Normal", "Fixed defect", "Reversible defect"][x-1])
        
        # Create feature array
        features = [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
        
        # Prediction button
        if st.button("🔮 Get Prediction", type="primary"):
            with st.spinner("Analyzing patient data..."):
                try:
                    # Make prediction
                    result = model.predict(features)
                    
                    # Display results
                    st.subheader("📊 Prediction Results")
                    
                    # Create a nice result display
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        if result['has_disease']:
                            st.error("🚨 **HIGH RISK**")
                            st.markdown("**Prediction: Heart Disease Detected**")
                        else:
                            st.success("✅ **LOW RISK**")
                            st.markdown("**Prediction: No Heart Disease**")
                    
                    with col2:
                        st.metric("Confidence", f"{result['confidence']:.1%}")
                    
                    with col3:
                        risk_level = "High" if result['has_disease'] else "Low"
                        st.metric("Risk Level", risk_level)
                    
                    # Probability breakdown
                    st.subheader("📈 Probability Breakdown")
                    prob_no_disease = result['probability'][0]
                    prob_disease = result['probability'][1]
                    
                    # Create a bar chart
                    fig = go.Figure(data=[
                        go.Bar(x=['No Heart Disease', 'Heart Disease'], 
                              y=[prob_no_disease, prob_disease],
                              marker_color=['green', 'red'])
                    ])
                    fig.update_layout(
                        title="Prediction Probabilities",
                        yaxis_title="Probability",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Feature importance
                    st.subheader("🔍 Feature Importance")
                    feature_importance = model.get_feature_importance()
                    fig_importance = px.bar(
                        feature_importance.head(10),
                        x='coefficient',
                        y='feature',
                        orientation='h',
                        title="Top 10 Most Important Features",
                        color='coefficient',
                        color_continuous_scale='RdBu'
                    )
                    st.plotly_chart(fig_importance, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")

elif page == "Model Information":
    st.header("📋 Model Information")
    
    st.subheader("Model Details")
    st.markdown("""
    **Model Type:** Logistic Regression
    
    **Dataset:** UCI Heart Disease Dataset
    
    **Features Used:**
    - Age
    - Sex (0 = Female, 1 = Male)
    - Chest Pain Type (0-3)
    - Resting Blood Pressure
    - Serum Cholesterol
    - Fasting Blood Sugar
    - Resting ECG Results
    - Maximum Heart Rate
    - Exercise Induced Angina
    - ST Depression
    - Slope of Peak Exercise ST
    - Number of Major Vessels
    - Thalassemia
    
    **Target:** Heart Disease (0 = No, 1 = Yes)
    """)
    
    if model is not None:
        st.subheader("Model Performance")
        
        # Load data to show performance metrics
        df = model.load_data('heart.csv')
        if df is not None:
            X, y = model.prepare_data(df)
            results = model.train_model(X, y)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Accuracy", f"{results['accuracy']:.1%}")
            
            with col2:
                # Calculate precision and recall from confusion matrix
                tn, fp, fn, tp = results['confusion_matrix'].ravel()
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                st.metric("Precision", f"{precision:.1%}")
            
            with col3:
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                st.metric("Recall", f"{recall:.1%}")
            
            # Confusion Matrix
            st.subheader("Confusion Matrix")
            cm = results['confusion_matrix']
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Predicted No Disease', 'Predicted Disease'],
                y=['Actual No Disease', 'Actual Disease'],
                colorscale='Blues',
                text=cm,
                texttemplate="%{text}",
                textfont={"size": 16}
            ))
            fig_cm.update_layout(title="Confusion Matrix")
            st.plotly_chart(fig_cm, use_container_width=True)

elif page == "Data Analysis":
    st.header("📊 Data Analysis")
    
    # Load and display dataset information
    df = model.load_data('heart.csv') if model else None
    
    if df is not None:
        st.subheader("Dataset Overview")
        st.write(f"**Total Records:** {len(df)}")
        st.write(f"**Features:** {len(df.columns) - 1}")
        st.write(f"**Target Distribution:**")
        
        # Target distribution
        target_counts = df['target'].value_counts()
        fig_target = px.pie(
            values=target_counts.values,
            names=['No Heart Disease', 'Heart Disease'],
            title="Target Distribution"
        )
        st.plotly_chart(fig_target, use_container_width=True)
        
        # Feature distributions
        st.subheader("Feature Distributions")
        
        # Select features to plot
        numeric_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        selected_features = st.multiselect(
            "Select features to visualize:",
            numeric_features,
            default=numeric_features[:3]
        )
        
        if selected_features:
            fig_dist = px.histogram(
                df,
                x=selected_features[0],
                color='target',
                title=f"Distribution of {selected_features[0]} by Target",
                color_discrete_map={0: 'green', 1: 'red'}
            )
            st.plotly_chart(fig_dist, use_container_width=True)
        
        # Correlation heatmap
        st.subheader("Feature Correlations")
        corr_matrix = df.corr()
        fig_corr = px.imshow(
            corr_matrix,
            title="Feature Correlation Heatmap",
            color_continuous_scale='RdBu'
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Raw data
        st.subheader("Raw Data Preview")
        st.dataframe(df.head(10))
    else:
        st.error("Could not load the dataset.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Built with ❤️ using Streamlit and Scikit-learn</p>
    <p>Data source: UCI Heart Disease Dataset</p>
</div>
""", unsafe_allow_html=True) 