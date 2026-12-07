
from fastapi import FastAPI, HTTPException
from pathlib import Path
import pandas as pd
import anomaly as anomaly_detector
import anomaly
import os
from datetime import date
from llm_agent import SmartEnergyAgent
app = FastAPI(
    title="Energy Intelligence API",
    description="Backend API for Energy Intelligence Platform",
    version="1.0.0"
)

# Locate the existing energy dataset
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = Path(
    os.getenv("DATA_DIR", str(BASE_DIR / "data"))
)

if not DATA_DIR.is_absolute():
    DATA_DIR = BASE_DIR / DATA_DIR

DATA_PATH = DATA_DIR / "energy.csv"


@app.get("/")
def home():
    return {
        "message": "Welcome to Energy Intelligence API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Energy Intelligence Backend"
    }


@app.get("/api/energy/summary")
def energy_summary():

    try:
        # Read the existing energy dataset
        df = pd.read_csv(DATA_PATH)

        # Check required columns
        required_columns = {"timestamp", "block", "kwh"}

        if not required_columns.issubset(df.columns):
            raise HTTPException(
                status_code=500,
                detail="Energy dataset is missing required columns"
            )

        # Convert timestamp into datetime
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], errors="coerce"
        )

        df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")

        # Remove invalid readings
        df = df.dropna(subset=["timestamp", "block", "kwh"])

        if df.empty:
            raise HTTPException(
                status_code=500,
                detail="No valid energy readings found"
            )

        # Calculate total and average consumption
        total_energy = float(df["kwh"].sum())
        average_energy = float(df["kwh"].mean())

        # Calculate block-wise consumption
        block_usage = (
            df.groupby("block")["kwh"]
            .sum()
            .sort_values(ascending=False)
        )

        highest_block = str(block_usage.index[0])

        return {
            "total_energy_kwh": round(total_energy, 2),
            "average_energy_kwh": round(average_energy, 2),
            "highest_consuming_block": highest_block,
            "block_wise_consumption": {
                str(block): round(float(value), 2)
                for block, value in block_usage.items()
            },
            "total_readings": int(len(df)),
            "start_date": str(df["timestamp"].min().date()),
            "end_date": str(df["timestamp"].max().date())
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to calculate energy summary: {str(e)}"
        )
@app.get("/api/energy/anomalies")
def get_energy_anomalies():

    try:
        # Load energy data
        df = anomaly_detector.load(str(DATA_PATH))

        # Run existing anomaly detection
        result = anomaly_detector.detect(df)

        # Select only detected anomalies
        detected = result[result["anomaly"] == True].copy()

        # Count anomalies in each block
        block_counts = (
            detected.groupby("block")
            .size()
            .to_dict()
        )

        # Get the latest 20 anomalies
        latest = detected.sort_values(
            "timestamp", ascending=False
        ).head(20)

        records = []

        for _, row in latest.iterrows():
            records.append({
                "timestamp": row["timestamp"].isoformat(),
                "block": str(row["block"]),
                "building_id": int(row["building_id"]),
                "kwh": float(row["kwh"]),
                "reason": str(row["reason"]),
                "iso_flag": bool(row["iso_flag"]),
                "rule_flag": bool(row["rule_flag"])
            })

        return {
            "analysis_type": "Historical anomaly detection",
            "total_anomalies": int(len(detected)),
            "anomalies_by_block": block_counts,
            "latest_anomalies": records
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Anomaly detection failed: {str(e)}"
        )
    
@app.get("/api/energy/evaluation")
def energy_evaluation():
    data = anomaly.load(str(DATA_PATH))

    overall = anomaly.evaluate(data)
    by_block = anomaly.evaluate_by_block(data)
    data_quality = anomaly.quality(data)

    def records(df):
        return (
            df.astype(object)
              .where(pd.notna(df), None)
              .to_dict(orient="records")
        )

    return {
        "evaluation_type": "Evaluation using artificially planted spikes",
        "overall_evaluation": records(overall),
        "block_wise_evaluation": records(by_block),
        "data_quality": records(data_quality)
    }

@app.get("/api/energy/daily")
def daily_energy():

    try:
        df = pd.read_csv(DATA_PATH)

        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")

        df = df.dropna(subset=["timestamp", "kwh", "block"])

        # Extract date from timestamp
        df["date"] = df["timestamp"].dt.date

        # Calculate daily consumption for each block
        daily_usage = (
            df.groupby(["date", "block"])["kwh"]
            .sum()
            .reset_index()
        )

        records = []

        for _, row in daily_usage.iterrows():
            records.append({
                "date": str(row["date"]),
                "block": str(row["block"]),
                "energy_kwh": round(float(row["kwh"]), 2)
            })

        return {
            "total_records": len(records),
            "daily_consumption": records
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to calculate daily consumption: {str(e)}"
        )
@app.get("/api/energy/range")
def energy_by_date_range(
    start_date: date,
    end_date: date
):
    try:
        if start_date > end_date:
            raise HTTPException(
                status_code=400,
                detail="Start date cannot be after end date"
            )

        df = pd.read_csv(DATA_PATH)

        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")

        df = df.dropna(subset=["timestamp", "kwh", "block"])

        # Filter the requested date range
        df = df[
            (df["timestamp"].dt.date >= start_date) &
            (df["timestamp"].dt.date <= end_date)
        ]

        if df.empty:
            return {
                "total_records": 0,
                "daily_consumption": []
            }

        daily = (
            df.assign(date=df["timestamp"].dt.date)
            .groupby(["date", "block"])["kwh"]
            .sum()
            .reset_index()
        )

        records = [
            {
                "date": str(row["date"]),
                "block": str(row["block"]),
                "energy_kwh": round(float(row["kwh"]), 2)
            }
            for _, row in daily.iterrows()
        ]

        return {
            "start_date": str(start_date),
            "end_date": str(end_date),
            "total_records": len(records),
            "daily_consumption": records
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve energy data: {str(e)}"
        )
@app.get("/api/energy/cost")
def energy_cost(
    start_date: date,
    end_date: date,
    tariff_per_kwh: float = 8.0
):
    try:
        if start_date > end_date:
            raise HTTPException(
                status_code=400,
                detail="Start date cannot be after end date"
            )

        if tariff_per_kwh < 0:
            raise HTTPException(
                status_code=400,
                detail="Tariff cannot be negative"
            )

        df = pd.read_csv(DATA_PATH)

        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")

        df = df.dropna(subset=["timestamp", "kwh", "block"])

        # Filter selected dates
        df = df[
            (df["timestamp"].dt.date >= start_date) &
            (df["timestamp"].dt.date <= end_date)
        ]

        if df.empty:
            return {
                "message": "No energy data found for this date range",
                "total_energy_kwh": 0,
                "total_cost": 0,
                "block_wise_cost": {}
            }

        # Calculate block-wise energy
        block_energy = df.groupby("block")["kwh"].sum()

        # Calculate electricity cost
        block_cost = block_energy * tariff_per_kwh

        return {
            "start_date": str(start_date),
            "end_date": str(end_date),
            "tariff_per_kwh": tariff_per_kwh,
            "total_energy_kwh": round(float(block_energy.sum()), 2),
            "total_cost": round(float(block_cost.sum()), 2),
            "block_wise_cost": {
                str(block): round(float(cost), 2)
                for block, cost in block_cost.items()
            }
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to calculate energy cost: {str(e)}"
        )
@app.get("/api/energy/forecast")
def energy_forecast(
    block: str = None,
    weeks: int = 4
):
    try:
        if weeks < 1 or weeks > 12:
            raise HTTPException(
                status_code=400,
                detail="Weeks must be between 1 and 12"
            )

        # Load the energy dataset
        df = pd.read_csv(DATA_PATH)

        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")

        df = df.dropna(
            subset=["timestamp", "block", "kwh"]
        )

        # Check whether the requested block exists
        if block:
            available_blocks = df["block"].unique()

            if block.lower() not in [
                b.lower() for b in available_blocks
            ]:
                raise HTTPException(
                    status_code=404,
                    detail=f"Block not found. Available blocks: {list(available_blocks)}"
                )

            block = next(
                b for b in available_blocks
                if b.lower() == block.lower()
            )

        # Initialize the existing forecasting agent
        agent = SmartEnergyAgent(
            df,
            tariff=8.0,
            co2=0.727
        )

        # Generate the 7-day forecast
        result = agent.forecast_next_week(
            block=block,
            weeks=weeks
        )

        if "error" in result:
            raise HTTPException(
                status_code=400,
                detail=result["error"]
            )

        return result

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Forecast generation failed: {str(e)}"
        )