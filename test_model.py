import joblib
import pandas as pd

# Load model
model = joblib.load("crop_model.joblib")
scaler = joblib.load("scaler.joblib")

# Example input
sample = pd.DataFrame([{
    "N": 90,
    "P": 42,
    "K": 43,
    "temperature": 22,
    "humidity": 80,
    "ph": 6.5,
    "rainfall": 200
}])

sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)
print("Predicted crop:", prediction[0])
