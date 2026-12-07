import os
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(
    os.getenv("DATA_DIR", str(BASE_DIR / "data"))
)

if not DATA_DIR.is_absolute():
    DATA_DIR = BASE_DIR / DATA_DIR


from cost_optimization_agent import CostOptimizationAgent
import maintenance


def generate_facility_report(
    energy_df,
    tariff=8.0,
    co2_factor=0.727,
    maintenance_results=None
):
    """
    Coordinate the facility agents and generate
    one combined facility intelligence report.
    """

    report = {
        "energy": {},
        "maintenance": {},
        "occupancy": {},
        "security": {},
        "cost_optimization": {},
        "nasa_maintenance": {},
        "recommendations": []
    }

    # ---------------------------------
    # 1. ENERGY ANALYSIS
    # ---------------------------------
    if energy_df is not None and not energy_df.empty:

        total_energy = float(energy_df["kwh"].sum())
        total_cost = total_energy * tariff
        total_co2 = total_energy * co2_factor

        report["energy"] = {
            "total_energy_kwh": round(total_energy, 2),
            "total_cost_rs": round(total_cost, 2),
            "co2_emissions_kg": round(total_co2, 2)
        }

        report["recommendations"].append(
            "Monitor electricity consumption and investigate "
            "unusually high usage."
        )

    # ---------------------------------
    # 2. MAINTENANCE AGENT
    # ---------------------------------
    try:
        if maintenance_results is None:
            maintenance_results = maintenance.run()

        status, orders, history, metrics = maintenance_results

        report["maintenance"] = {
            "total_assets": len(status),
            "critical_assets": int(
                (status["status"] == "Critical").sum()
            ),
            "warning_assets": int(
                (status["status"] == "Warning").sum()
            ),
            "work_orders": len(orders),
            "status": status,
            "orders": orders,
            "metrics": metrics
        }

        if report["maintenance"]["critical_assets"] > 0:
            report["recommendations"].append(
                "Prioritize maintenance for assets marked Critical."
            )

    except Exception as e:
        report["maintenance"]["error"] = str(e)

    # ---------------------------------
    # 3. OCCUPANCY ANALYSIS
    # ---------------------------------
    occupancy_path = DATA_DIR / "Occupancy.csv"

    try:
        if os.path.exists(occupancy_path):

            occupancy_df = pd.read_csv(occupancy_path)

            if "Occupancy" in occupancy_df.columns:

                occupied = int(
                    (occupancy_df["Occupancy"] == 1).sum()
                )

                total = len(occupancy_df)

                occupancy_percentage = (
                    occupied / total * 100 if total > 0 else 0
                )

                report["occupancy"] = {
                    "total_readings": total,
                    "occupied_readings": occupied,
                    "occupancy_percentage": round(
                        occupancy_percentage, 2
                    )
                }

                report["recommendations"].append(
                    "Use occupancy patterns to review space "
                    "utilization and energy scheduling."
                )

    except Exception as e:
        report["occupancy"]["error"] = str(e)

    # ---------------------------------
    # 4. SECURITY AGENT
    # ---------------------------------
    security_path = DATA_DIR / "security_alerts.csv"

    try:
        if os.path.exists(security_path):

            security_df = pd.read_csv(security_path)

            report["security"] = {
                "total_alerts": len(security_df),
                "alerts": security_df
            }

            if len(security_df) > 0:
                report["recommendations"].append(
                    "Review generated security alerts "
                    "and verify them with authorized staff."
                )

        else:
            report["security"] = {
                "total_alerts": 0,
                "message": "Security alerts file not found."
            }

    except Exception as e:
        report["security"]["error"] = str(e)

    # ---------------------------------
    # 5. COST OPTIMIZATION AGENT
    # ---------------------------------
    try:
        cost_agent = CostOptimizationAgent(
            energy_df,
            tariff=tariff,
            co2_factor=co2_factor
        )

        cost_analysis = cost_agent.analyze_costs()
        opportunities = cost_agent.identify_opportunities()
        savings = cost_agent.savings_scenario(percentage=10)
        recommendations = cost_agent.generate_recommendations()

        report["cost_optimization"] = {
            "cost_analysis": cost_analysis,
            "opportunities": opportunities,
            "savings_scenario": savings,
            "recommendations": recommendations
        }

        if opportunities:
            report["recommendations"].append(
                "Review the blocks identified by the Cost "
                "Optimization Agent for possible savings."
            )

    except Exception as e:
        report["cost_optimization"]["error"] = str(e)

    # ---------------------------------
    # 6. NASA PREDICTIVE MAINTENANCE
    # ---------------------------------
    health_path = "models/engine_health_scores.csv"
    schedule_path = "models/maintenance_schedule.csv"

    try:
        if os.path.exists(health_path):

            health_df = pd.read_csv(health_path)

            report["nasa_maintenance"]["engine_count"] = len(
                health_df
            )

            report["nasa_maintenance"]["health_data"] = health_df

        if os.path.exists(schedule_path):

            schedule_df = pd.read_csv(schedule_path)

            report["nasa_maintenance"]["scheduled_tasks"] = len(
                schedule_df
            )

            report["nasa_maintenance"]["schedule"] = schedule_df

    except Exception as e:
        report["nasa_maintenance"]["error"] = str(e)

    return report
