
import pandas as pd


class CostOptimizationAgent:
    """
    Analyzes facility electricity costs and identifies
    potential cost-saving opportunities.
    """

    def __init__(self, energy_df, tariff=8.0, co2_factor=0.727):
        self.df = energy_df.copy()
        self.tariff = tariff
        self.co2_factor = co2_factor

        required_columns = ["timestamp", "block", "kwh"]

        for col in required_columns:
            if col not in self.df.columns:
                raise ValueError(f"Missing required column: {col}")

        self.df["timestamp"] = pd.to_datetime(self.df["timestamp"])
        self.df["kwh"] = pd.to_numeric(self.df["kwh"], errors="coerce")
        self.df = self.df.dropna(subset=required_columns)

    # 1. Calculate electricity cost for each block
    def analyze_costs(self):
        summary = (
            self.df.groupby("block")
            .agg(
                total_consumption_kwh=("kwh", "sum"),
                average_consumption_kwh=("kwh", "mean")
            )
            .reset_index()
        )

        summary["total_cost_rs"] = (
            summary["total_consumption_kwh"] * self.tariff
        )

        summary["co2_emissions_kg"] = (
            summary["total_consumption_kwh"] * self.co2_factor
        )

        return summary.round(2)

    # 2. Identify blocks with higher electricity costs
    def identify_opportunities(self):
        summary = self.analyze_costs()

        average_cost = summary["total_cost_rs"].mean()

        opportunities = []

        for _, row in summary.iterrows():

            if row["total_cost_rs"] > average_cost:
                opportunities.append({
                    "block": row["block"],
                    "current_cost_rs": round(
                        row["total_cost_rs"], 2
                    ),
                    "finding": "Higher-than-average electricity cost",
                    "recommendation": (
                        "Review operating hours, HVAC usage "
                        "and unnecessary electricity consumption."
                    )
                })

        return opportunities

    # 3. Calculate potential savings
    def savings_scenario(self, percentage=10, block=None):

        if percentage <= 0 or percentage > 100:
            raise ValueError(
                "Percentage must be greater than 0 and at most 100."
            )

        summary = self.analyze_costs()

        if block:
            summary = summary[
                summary["block"].str.lower() == block.lower()
            ]

            if summary.empty:
                return {"error": f"Block {block} not found."}

        total_kwh = summary["total_consumption_kwh"].sum()
        current_cost = total_kwh * self.tariff

        saved_kwh = total_kwh * percentage / 100
        saved_cost = saved_kwh * self.tariff

        reduced_cost = current_cost - saved_cost
        co2_reduction = saved_kwh * self.co2_factor

        return {
            "scope": block if block else "All blocks",
            "reduction_percentage": percentage,
            "current_consumption_kwh": round(total_kwh, 2),
            "current_cost_rs": round(current_cost, 2),
            "potential_savings_kwh": round(saved_kwh, 2),
            "potential_savings_rs": round(saved_cost, 2),
            "estimated_reduced_cost_rs": round(reduced_cost, 2),
            "potential_co2_reduction_kg": round(
                co2_reduction, 2
            )
        }

    # 4. Generate cost-saving recommendations
    def generate_recommendations(self):

        opportunities = self.identify_opportunities()

        recommendations = []

        for item in opportunities:
            recommendations.append({
                "block": item["block"],
                "priority": "Review",
                "finding": item["finding"],
                "action": item["recommendation"]
            })

        if not recommendations:
            recommendations.append({
                "block": "All blocks",
                "priority": "Monitor",
                "finding": "No block has above-average electricity cost.",
                "action": (
                    "Continue monitoring electricity consumption "
                    "and review operating schedules."
                )
            })

        return recommendations

    # 5. Calculate simple ROI when investment cost is provided
    def calculate_roi(self, investment_cost, monthly_savings):

        if investment_cost <= 0 or monthly_savings <= 0:
            raise ValueError(
                "Investment cost and monthly savings must be positive."
            )

        payback_months = investment_cost / monthly_savings
        annual_savings = monthly_savings * 12
        roi_percentage = (
            (annual_savings - investment_cost)
            / investment_cost
        ) * 100

        return {
            "investment_cost_rs": round(investment_cost, 2),
            "monthly_savings_rs": round(monthly_savings, 2),
            "annual_savings_rs": round(annual_savings, 2),
            "payback_period_months": round(payback_months, 2),
            "annual_roi_percentage": round(roi_percentage, 2)
        }


if __name__ == "__main__":

    data = pd.read_csv("data/energy.csv")

    agent = CostOptimizationAgent(
        data,
        tariff=8.0,
        co2_factor=0.727
    )

    print("\nFACILITY ELECTRICITY COST ANALYSIS")
    print(agent.analyze_costs().to_string(index=False))

    print("\nCOST OPTIMIZATION OPPORTUNITIES")
    print(agent.identify_opportunities())

    print("\n10% SAVINGS SCENARIO")
    print(agent.savings_scenario(percentage=10))

    print("\nRECOMMENDATIONS")
    print(agent.generate_recommendations())

    print("\nROI ANALYSIS")
    print(agent.calculate_roi(
        investment_cost=50000,
        monthly_savings=10000
    ))
