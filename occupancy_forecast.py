
import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("data/Occupancy.csv")

# 2. Prepare timestamps
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# 3. Create a target: occupancy exactly 10 minutes later
future = df[["date", "Occupancy"]].copy()
future["date"] = future["date"] - pd.Timedelta(minutes=10)
future = future.rename(
    columns={"Occupancy": "FutureOccupancy"}
)

# Match current readings with readings 10 minutes later
df = df.merge(future, on="date", how="inner")

# 4. Extract time features from current readings
df["Hour"] = df["date"].dt.hour
df["Minute"] = df["date"].dt.minute
df["Day"] = df["date"].dt.day_of_week

# 5. Select features and future target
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
y = df["FutureOccupancy"]

print("Forecasting records:", len(df))

# 6. Chronological train-test split
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# 7. Train forecasting model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# 8. Evaluate
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions) * 100

print("\n10-Minute Occupancy Forecast Results")
print("Accuracy:", round(accuracy, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 9. Save forecasting model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/occupancy_forecast_model.pkl"
)

print("\nForecasting model saved successfully!")
