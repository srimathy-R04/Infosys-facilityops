
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("data/Occupancy.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Prepare 10-minute future occupancy target
future = df[["date", "Occupancy"]].copy()
future["date"] = future["date"] - pd.Timedelta(minutes=10)
future = future.rename(columns={"Occupancy": "FutureOccupancy"})

df = df.merge(future, on="date", how="inner")

# Extract time features
df["Hour"] = df["date"].dt.hour
df["Minute"] = df["date"].dt.minute
df["Day"] = df["date"].dt.day_of_week

features = [
    "Temperature", "Humidity", "Light", "CO2",
    "HumidityRatio", "Hour", "Minute", "Day"
]

X = df[features]
y = df["FutureOccupancy"]

# Same chronological 80/20 split
split = int(len(df) * 0.8)

X_test = X.iloc[split:]
y_test = y.iloc[split:]

# Baseline: current occupancy predicts future occupancy
baseline_predictions = df["Occupancy"].iloc[split:]

baseline_accuracy = accuracy_score(
    y_test, baseline_predictions
)

# Load trained AI model
model = joblib.load("models/occupancy_forecast_model.pkl")
ai_predictions = model.predict(X_test)

ai_accuracy = accuracy_score(y_test, ai_predictions)

print("\n===== FORECAST BASELINE COMPARISON =====")
print(f"Test records: {len(y_test)}")
print(f"Baseline Accuracy: {baseline_accuracy * 100:.2f}%")
print(f"AI Model Accuracy: {ai_accuracy * 100:.2f}%")

print("\nAI Model Classification Report:")
print(classification_report(y_test, ai_predictions))
