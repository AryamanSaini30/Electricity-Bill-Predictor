import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Load the dataset
data = pd.read_csv('electricity_bill_new.csv')

# Preprocess (example steps)
data = pd.get_dummies(data, columns=['City', 'Company'], drop_first=True)

# Define features and target variable
X = data.drop(['ElectricityBill'], axis=1)
y = data['ElectricityBill']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Sidebar for model selection
st.sidebar.title("Model Selection")
model_choice = st.sidebar.selectbox("Choose a model", ("Random Forest", "Gradient Boosting"))

# Train the selected model
if model_choice == "Random Forest":
    model = RandomForestRegressor(n_estimators=100, random_state=42)
else:
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)

model.fit(X_train, y_train)

# User input for appliance usage data
st.write("### Enter Appliance Usage Data")
# Assuming these are the features used in training
air_conditioner = st.number_input("Air Conditioner Usage", min_value=0.0, max_value=1000.0, value=0.0)
city_chennai = st.checkbox("City Chennai")
city_dahej = st.checkbox("City Dahej")
city_faridabad = st.checkbox("City Faridabad")
city_gurgaon = st.checkbox("City Gurgaon")
city_hyderabad = st.checkbox("City Hyderabad")
city_kolkata = st.checkbox("City Kolkata")
city_mumbai = st.checkbox("City Mumbai")
city_nagpur = st.checkbox("City Nagpur")
city_navi_mumbai = st.checkbox("City Navi Mumbai")
city_new_delhi = st.checkbox("City New Delhi")
city_noida = st.checkbox("City Noida")
city_pune = st.checkbox("City Pune")
city_ratnagiri = st.checkbox("City Ratnagiri")
city_shimla = st.checkbox("City Shimla")
# Add more features as needed

# Create a DataFrame for the input data with the same structure as training data
input_data = pd.DataFrame({
    'AirConditioner': [air_conditioner],
    'City_Chennai': [1 if city_chennai else 0],
    'City_Dahej': [1 if city_dahej else 0],
    'City_Faridabad': [1 if city_faridabad else 0],
    'City_Gurgaon': [1 if city_gurgaon else 0],
    'City_Hyderabad': [1 if city_hyderabad else 0],
    'City_Kolkata': [1 if city_kolkata else 0],
    'City_Mumbai': [1 if city_mumbai else 0],
    'City_Nagpur': [1 if city_nagpur else 0],
    'City_Navi Mumbai': [1 if city_navi_mumbai else 0],
    'City_New Delhi': [1 if city_new_delhi else 0],
    'City_Noida': [1 if city_noida else 0],
    'City_Pune': [1 if city_pune else 0],
    'City_Ratnagiri': [1 if city_ratnagiri else 0],
    'City_Shimla': [1 if city_shimla else 0],
    # Add more features as needed
})

# Predict electricity consumption
predicted_consumption = model.predict(input_data)

# Display prediction
st.write(f"### Predicted Electricity Consumption: {predicted_consumption[0]}")

# Evaluation
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Display results
st.write(f"### {model_choice} Model Results")
st.write(f"Mean Squared Error: {mse}")
st.write(f"Mean Absolute Error: {mae}")
st.write(f"R2 Score: {r2}")

# Visualization
st.write("### Actual vs Predicted Values")
st.scatter_chart(pd.DataFrame({'Actual': y_test, 'Predicted': y_pred}))