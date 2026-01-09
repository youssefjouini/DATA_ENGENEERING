import joblib
import pandas as pd
import numpy as np

# Load the delay model and features
model_delay = joblib.load('backend/delay_model.pkl')
delay_features = joblib.load('backend/delay_features.pkl')

print("Delay features expected:", delay_features)

# Create sample data for testing
sample_data = {
    'airline': 'American Airlines Inc.',
    'origin_city': 'New York, NY',
    'dest_city': 'Los Angeles, CA',
    'date': '2024-01-15',  # Will be converted to day of year
    'distance': 2475,
    'dep_time': '08:00',  # Will be converted to minutes
    'arr_time': '11:30',  # Will be converted to minutes
    'o_prcp': 0.0,  # Origin precipitation
    'o_snow': 0.0,
    'o_snwd': 0.0,
    'o_tmax': 25.0,  # Origin max temp
    'o_tmin': 15.0,  # Origin min temp
    'd_prcp': 0.0,  # Destination precipitation
    'd_snow': 0.0,
    'd_snwd': 0.0,
    'd_tmax': 30.0,  # Destination max temp
    'd_tmin': 20.0   # Destination min temp
}

# Convert to appropriate types (similar to the app logic)
for key in sample_data:
    if key in ['distance', 'o_prcp', 'o_snow', 'o_snwd', 'o_tmax', 'o_tmin', 'd_prcp', 'd_snow', 'd_snwd', 'd_tmax', 'd_tmin']:
        sample_data[key] = float(sample_data[key])
    elif key in ['dep_time', 'arr_time']:
        # Convert time to minutes past midnight
        if sample_data[key]:
            time_obj = pd.to_datetime(sample_data[key]).time()
            sample_data[key] = time_obj.hour * 60 + time_obj.minute
        else:
            sample_data[key] = 0
    elif key == 'date':
        # Convert date to day of year
        if sample_data[key]:
            date_obj = pd.to_datetime(sample_data[key])
            sample_data[key] = date_obj.dayofyear
        else:
            sample_data[key] = 1

# Create DataFrame with all features in order
df = pd.DataFrame([sample_data])
for col in delay_features:
    if col not in df.columns:
        df[col] = 0
df = df[delay_features]

print("DataFrame columns:", df.columns.tolist())
print("DataFrame shape:", df.shape)
print("Sample data for prediction:")
print(df.head())

# Predict delay minutes
predicted_delay = model_delay.predict(df)[0]

print(f"\nPredicted delay: {predicted_delay:.1f} minutes")

# If model supports probability, get it
if hasattr(model_delay, 'predict_proba'):
    prob_delay = model_delay.predict_proba(df)[0][1]  # Probability of delay > 0
    print(f"Probability of delay: {prob_delay:.3f}")
else:
    print("Model does not support probability prediction")
