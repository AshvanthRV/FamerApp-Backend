import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

# Example dataset (replace with real dataset later)
data = pd.read_csv("Crop_recommendation.csv")
df = pd.DataFrame(data)
    
X = df.drop("label", axis=1)
y = df["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Save model & scaler
joblib.dump(model, "crop_model.joblib")
joblib.dump(scaler, "scaler.joblib")

print("✅ Model trained and saved successfully!")
