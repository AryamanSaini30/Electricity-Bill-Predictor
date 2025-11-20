import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split

# Set page configuration
st.set_page_config(
    page_title="Electricity Bill Predictor",
    page_icon="⚡",
    layout="wide"
)

# Function to load or train models
@st.cache_resource
def load_or_train_models():
    # Check if models are already saved
    if os.path.exists('rf_model.pkl') and os.path.exists('gb_model.pkl'):
        with open('rf_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        with open('gb_model.pkl', 'rb') as f:
            gb_model = pickle.load(f)
    else:
        # Load the dataset
        data = pd.read_csv('electricity_bill_new.csv')
        
        # Preprocess
        data_encoded = pd.get_dummies(data, columns=['City', 'Company'], drop_first=True)
        
        # Define features and target variable
        X = data_encoded.drop(['ElectricityBill'], axis=1)
        y = data_encoded['ElectricityBill']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train Random Forest Model
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        
        # Train Gradient Boosting Model
        gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        gb_model.fit(X_train, y_train)
        
        # Save models
        with open('rf_model.pkl', 'wb') as f:
            pickle.dump(rf_model, f)
        with open('gb_model.pkl', 'wb') as f:
            pickle.dump(gb_model, f)
    
    return rf_model, gb_model

# Load the dataset for reference values and model training
@st.cache_data
def load_data():
    data = pd.read_csv('electricity_bill_new.csv')
    return data

# Main function
def main():
    # Load data and models
    data = load_data()
    rf_model, gb_model = load_or_train_models()
    
    # Get unique cities and companies
    cities = sorted(data['City'].unique())
    companies = sorted(data['Company'].unique())
    
    # App title and description
    st.title("⚡ Electricity Bill Prediction App")
    st.markdown("""
    This app predicts your electricity bill based on your appliance usage and other factors.
    Enter your details below to get an estimate from two different machine learning models.
    """)
    
    # Create sidebar for inputs
    st.sidebar.header("Input Parameters")
    
    # Create two columns for appliance inputs - focusing on the most important ones
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        fan = st.number_input("Number of Fans", min_value=0, max_value=30, value=10)
        refrigerator = st.number_input("Number of Refrigerators", min_value=0, max_value=30, value=1)
        ac = st.number_input("Number of Air Conditioners", min_value=0, max_value=10, value=1)
    
    with col2:
        tv = st.number_input("Number of Televisions", min_value=0, max_value=30, value=1)
        monthly_hours = st.number_input("Monthly Usage Hours", min_value=200, max_value=800, value=400)
        tariff_rate = st.number_input("Tariff Rate (₹)", min_value=7.0, max_value=10.0, value=8.5, step=0.1)
    
    # Dropdown for city
    city = st.sidebar.selectbox("City", cities)
    
    # Advanced options in an expander to declutter the interface
    with st.sidebar.expander("Advanced Options"):
        month = st.slider("Month (1-12)", 1, 12, 6)
        monitor = st.number_input("Number of Monitors", min_value=0, max_value=20, value=1)
        motor_pump = st.number_input("Number of Motor Pumps", min_value=0, max_value=10, value=0)
        company = st.selectbox("Electricity Provider", companies)
    
    # Button to predict
    predict_button = st.sidebar.button("Predict Electricity Bill")
    
    # Main content area
    if predict_button:
        # Create a dataframe for the input
        input_data = {
            'Fan': fan,
            'Refrigerator': refrigerator,
            'AirConditioner': ac,
            'Television': tv,
            'Monitor': monitor,
            'MotorPump': motor_pump,
            'Month': month,
            'MonthlyHours': monthly_hours,
            'TariffRate': tariff_rate,
            'City': city,
            'Company': company
        }
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # One-hot encode categorical variables
        # First, combine with original data to ensure all categories are present
        combined_df = pd.concat([data, input_df], ignore_index=True)
        combined_encoded = pd.get_dummies(combined_df, columns=['City', 'Company'], drop_first=True)
        
        # Extract the encoded input row (last row)
        input_encoded = combined_encoded.iloc[-1:].drop(['ElectricityBill'], axis=1, errors='ignore')
        
        # Make predictions
        rf_prediction = rf_model.predict(input_encoded)[0]
        gb_prediction = gb_model.predict(input_encoded)[0]
        
        # Display predictions
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Random Forest Prediction")
            st.markdown(f"<h1 style='text-align: center; color: #1E88E5;'>₹{rf_prediction:.2f}</h1>", unsafe_allow_html=True)
        
        with col2:
            st.subheader("Gradient Boosting Prediction")
            st.markdown(f"<h1 style='text-align: center; color: #43A047;'>₹{gb_prediction:.2f}</h1>", unsafe_allow_html=True)
        
        # Average prediction
        avg_prediction = (rf_prediction + gb_prediction) / 2
        st.subheader("Average Prediction")
        st.markdown(f"<h2 style='text-align: center; color: #FFA000;'>₹{avg_prediction:.2f}</h2>", unsafe_allow_html=True)
        
        # Display breakdown of bill
        st.subheader("Bill Breakdown")
        st.write(f"Base calculation: {monthly_hours} hours × ₹{tariff_rate} rate = ₹{monthly_hours * tariff_rate:.2f}")
        st.write("Note: The models factor in additional variables beyond simple multiplication.")
        
        # Feature importance
        st.subheader("Feature Importance")
        
        # Get feature importance from Random Forest model
        feature_importance = pd.DataFrame({
            'Feature': input_encoded.columns,
            'Importance': rf_model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        # Plot feature importance
        fig, ax = plt.subplots(figsize=(10, 6))
        feature_importance.head(10).plot(kind='barh', x='Feature', y='Importance', ax=ax)
        plt.title('Top 10 Features Affecting Electricity Bill')
        st.pyplot(fig)
        
        # Appliance impact analysis
        st.subheader("Appliance Impact Analysis")
        
        appliance_cols = ['Fan', 'Refrigerator', 'AirConditioner', 'Television', 'Monitor', 'MotorPump']
        appliance_impact = feature_importance[feature_importance['Feature'].isin(appliance_cols)]
        
        fig, ax = plt.subplots(figsize=(10, 4))
        appliance_impact.plot(kind='barh', x='Feature', y='Importance', ax=ax)
        plt.title('Impact of Each Appliance on Electricity Bill')
        st.pyplot(fig)
        
        # Tips to reduce bill
        st.subheader("Tips to Reduce Your Bill")
        tips = [
            "Reduce usage of high-impact appliances shown in the chart above",
            "Consider upgrading to energy-efficient appliances",
            "Use appliances during off-peak hours if your provider offers time-of-use rates",
            "Ensure proper maintenance of appliances, especially air conditioners and refrigerators",
            "Consider installing smart power strips to reduce standby power consumption"
        ]
        for tip in tips:
            st.markdown(f"- {tip}")
    
    else:
        # Display welcome message without the graph
        st.info("Enter your details in the sidebar and click 'Predict Electricity Bill' to see the prediction.")
        
        # Add some helpful information instead of the graph
        st.subheader("How to Use This App")
        st.markdown("""
        1. Enter the number of appliances you use in your home
        2. Specify your monthly usage hours and tariff rate
        3. Select your city
        4. Use the Advanced Options if needed
        5. Click 'Predict Electricity Bill' to see your estimated bill
        
        This app uses machine learning to predict your electricity bill based on your inputs.
        The prediction considers various factors including appliance usage patterns and regional differences.
        """)
        
        # Add information about the models
        st.subheader("About the Models")
        st.markdown("""
        This app uses two different machine learning models:
        
        - **Random Forest**: Good at handling complex relationships between variables
        - **Gradient Boosting**: Excellent at making precise predictions
        
        The final prediction is an average of both models for better accuracy.
        """)

if __name__ == "__main__":
    main()