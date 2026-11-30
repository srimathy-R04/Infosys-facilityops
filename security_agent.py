
import pandas as pd

# Load simulated security access data
df = pd.read_csv("data/security_logs.csv")

# Clean column values
df.columns = df.columns.str.strip()
df["Employee_ID"] = df["Employee_ID"].astype(str).str.strip()
df["Door_ID"] = df["Door_ID"].astype(str).str.strip()
df["Access_Status"] = df["Access_Status"].astype(str).str.strip()

# Clean and convert timestamps
raw_time = df["Timestamp"].astype(str).str.strip()

iso_mask = raw_time.str.match(r"^\d{4}-\d{2}-\d{2}")

df["Timestamp"] = pd.NaT

df.loc[iso_mask, "Timestamp"] = pd.to_datetime(
    raw_time[iso_mask],
    format="mixed",
    errors="coerce"
)

df.loc[~iso_mask, "Timestamp"] = pd.to_datetime(
    raw_time[~iso_mask],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

df = df.dropna(subset=["Timestamp"])
df = df.sort_values("Timestamp")

alerts = []

# 1. Detect repeated denied access attempts
denied = df[df["Access_Status"].str.lower() == "denied"]

for (employee, door), group in denied.groupby(
    ["Employee_ID", "Door_ID"]
):
    group = group.sort_values("Timestamp")

    for i in range(len(group)):
        start_time = group.iloc[i]["Timestamp"]
        window = group[
            (group["Timestamp"] >= start_time) &
            (group["Timestamp"] <= start_time + pd.Timedelta(minutes=10))
        ]

        if len(window) >= 3:
            alerts.append({
                "Alert_Type": "Repeated Denied Access",
                "Employee_ID": employee,
                "Door_ID": door,
                "Details": f"{len(window)} denied attempts within 10 minutes"
            })
            break

# 2. Detect unusual-hour access
for _, row in df.iterrows():
    hour = row["Timestamp"].hour

    if hour >= 22 or hour < 5:
        alerts.append({
            "Alert_Type": "Unusual Hour Access",
            "Employee_ID": row["Employee_ID"],
            "Door_ID": row["Door_ID"],
            "Details": f"Access at {row['Timestamp']}"
        })

# 3. Detect rapid access across multiple doors
for employee, group in df.groupby("Employee_ID"):
    group = group.sort_values("Timestamp")

    for i in range(len(group)):
        start_time = group.iloc[i]["Timestamp"]

        window = group[
            (group["Timestamp"] >= start_time) &
            (group["Timestamp"] <= start_time + pd.Timedelta(minutes=5))
        ]

        if window["Door_ID"].nunique() >= 3:
            alerts.append({
                "Alert_Type": "Suspicious Multi-Door Access",
                "Employee_ID": employee,
                "Door_ID": ", ".join(window["Door_ID"].unique()),
                "Details": "Access to 3 or more doors within 5 minutes"
            })
            break

# Display results
print("\n========== SECURITY AGENT ==========")
print("Total access records:", len(df))
print("Total security alerts:", len(alerts))

if alerts:
    print("\nSuspicious Activities:")
    for alert in alerts:
        print("\n", alert)
else:
    print("No suspicious activities detected.")

# Save alerts
pd.DataFrame(alerts).to_csv(
    "data/security_alerts.csv", index=False
)

print("\nSecurity alerts saved successfully!")
