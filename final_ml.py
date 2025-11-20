import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv('electricity_bill_new.csv')

# Preprocess (example steps)
data = pd.get_dummies(data, columns=['City', 'Company'], drop_first=True)

# Define features and target variable
X = data.drop(['ElectricityBill'], axis=1)
y = data['ElectricityBill']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest Model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Predictions for Random Forest
rf_y_pred = rf_model.predict(X_test)

# Evaluation for Random Forest
rf_mse = mean_squared_error(y_test, rf_y_pred)
rf_mae = mean_absolute_error(y_test, rf_y_pred)
rf_r2 = r2_score(y_test, rf_y_pred)

# Output results for Random Forest
print(f'Random Forest Model:')
print(f'MSE: {rf_mse}, MAE: {rf_mae}, R2 Score: {rf_r2}')

# Gradient Boosting Model
gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
gb_model.fit(X_train, y_train)

# Predictions for Gradient Boosting
gb_y_pred = gb_model.predict(X_test)

# Evaluation for Gradient Boosting
gb_mse = mean_squared_error(y_test, gb_y_pred)
gb_mae = mean_absolute_error(y_test, gb_y_pred)
gb_r2 = r2_score(y_test, gb_y_pred)

# Output results for Gradient Boosting
print(f'\nGradient Boosting Model:')
print(f'MSE: {gb_mse}, MAE: {gb_mae}, R2 Score: {gb_r2}')

# Visualization of Actual vs Predicted values for Random Forest
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.scatter(y_test, rf_y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.title('Random Forest: Actual vs Predicted')
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.grid()

# Visualization of Actual vs Predicted values for Gradient Boosting
plt.subplot(1, 2, 2)
plt.scatter(y_test, gb_y_pred, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.title('Gradient Boosting: Actual vs Predicted')
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.grid()

plt.tight_layout()
plt.show()