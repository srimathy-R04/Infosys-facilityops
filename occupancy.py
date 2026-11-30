
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load the dataset
df = pd.read_csv("data/Occupancy.csv")

# 2. Convert date column
df["date"] = pd.to_datetime(df["date"])

# 3. Extract time-based features
df["Hour"] = df["date"].dt.hour
df["Minute"] = df["date"].dt.minute
df["Day"] = df["date"].dt.dayofweek

# 4. Select input features and target
features = [
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio",
    "Hour",
    "Minute",
    "Day"
]

X = df[features]
y = df["Occupancy"]

# 5. Split data chronologically (80% training, 20% testing)
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# 6. Train Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)
# Save the trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/occupancy_model.pkl")

print("\nOccupancy model saved successfully!")
# 7. Evaluate the model
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions) * 100)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
# Load the saved model
loaded_model = joblib.load("models/occupancy_model.pkl")

# Sample sensor readings
sample = pd.DataFrame([{
    "Temperature": 23.5,
    "Humidity": 27.0,
    "Light": 450.0,
    "CO2": 600.0,
    "HumidityRatio": 0.0048,
    "Hour": 14,
    "Minute": 30,
    "Day": 1
}])

# Predict occupancy
result = loaded_model.predict(sample)[0]

if result == 1:
    print("\nRoom Status: OCCUPIED")
else:
    print("\nRoom Status: UNOCCUPIED")