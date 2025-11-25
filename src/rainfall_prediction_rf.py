import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib

# Load dataset
df = pd.read_csv("../data/rainfall_in_india_1901-2015.csv")

# Basic columns
rainfall_cols = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN',
                 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC', 'ANNUAL']

# Handle missing values
for col in rainfall_cols:
    df[col].fillna(df[col].mean(), inplace=True)

# Sort and create new features
df = df.sort_values(['SUBDIVISION', 'YEAR'])
df['PREV_YEAR_RAINFALL'] = df.groupby('SUBDIVISION')['ANNUAL'].shift(1)
df['MONSOON_RAINFALL'] = df['JUN'] + df['JUL'] + df['AUG'] + df['SEP']
df.dropna(inplace=True)

# Encode subdivision
le = LabelEncoder()
df['SUBDIVISION_ENCODED'] = le.fit_transform(df['SUBDIVISION'])

# Select features
feature_cols = ['YEAR', 'JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN',
                'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC',
                'SUBDIVISION_ENCODED', 'PREV_YEAR_RAINFALL', 'MONSOON_RAINFALL']

X = df[feature_cols]
y = df['ANNUAL']

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
split_year = 2010
train_mask = df['YEAR'] < split_year
test_mask = df['YEAR'] >= split_year

X_train = X_scaled[train_mask]
X_test = X_scaled[test_mask]
y_train = y[train_mask]
y_test = y[test_mask]

# Build model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)

print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

# Save model files
joblib.dump(model, "../models/rainfall_rf_model.pkl")
joblib.dump(scaler, "../models/rainfall_scaler.pkl")
joblib.dump(le, "../models/subdivision_encoder.pkl")

print("Model files saved successfully.")
