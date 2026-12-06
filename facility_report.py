
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from datetime import datetime


def generate_pdf_report(report, filename="Facility_Intelligence_Report.pdf"):

    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#163A5F"),
        fontSize=20,
        spaceAfter=12
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#176B87"),
        spaceBefore=14,
        spaceAfter=8
    )

    normal_style = styles["BodyText"]

    elements = []

    # REPORT TITLE
    elements.append(
        Paragraph("FACILITY INTELLIGENCE REPORT", title_style)
    )

    elements.append(
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            normal_style
        )
    )

    elements.append(Spacer(1, 20))

    # ENERGY
    elements.append(
        Paragraph("1. Energy Intelligence", heading_style)
    )

    energy = report.get("energy", {})

    if energy:
        data = [
            ["Metric", "Value"],
            ["Energy Consumption",
             f"{energy.get('total_energy_kwh', 0):,.2f} kWh"],
            ["Electricity Cost",
             f"Rs. {energy.get('total_cost_rs', 0):,.2f}"],
            ["CO2 Emissions",
             f"{energy.get('co2_emissions_kg', 0):,.2f} kg"]
        ]

        elements.append(create_table(data))

    # MAINTENANCE
    elements.append(
        Paragraph("2. Maintenance Intelligence", heading_style)
    )

    maintenance = report.get("maintenance", {})

    if "error" not in maintenance and maintenance:
        data = [
            ["Metric", "Value"],
            ["Total Assets", str(maintenance.get("total_assets", 0))],
            ["Critical Assets", str(maintenance.get("critical_assets", 0))],
            ["Warning Assets", str(maintenance.get("warning_assets", 0))],
            ["Work Orders", str(maintenance.get("work_orders", 0))]
        ]

        elements.append(create_table(data))
    else:
        elements.append(Paragraph("Maintenance information unavailable.", normal_style))

    # OCCUPANCY
    elements.append(
        Paragraph("3. Occupancy Intelligence", heading_style)
    )

    occupancy = report.get("occupancy", {})

    if occupancy and "error" not in occupancy:
        data = [
            ["Metric", "Value"],
            ["Total Readings", str(occupancy.get("total_readings", 0))],
            ["Occupied Readings", str(occupancy.get("occupied_readings", 0))],
            ["Historical Occupancy",
             f"{occupancy.get('occupancy_percentage', 0)}%"]
        ]

        elements.append(create_table(data))
    else:
        elements.append(Paragraph("Occupancy information unavailable.", normal_style))

    # SECURITY
    elements.append(
        Paragraph("4. Security Intelligence", heading_style)
    )

    security = report.get("security", {})

    if "error" not in security:
        data = [
            ["Metric", "Value"],
            ["Generated Security Alerts",
             str(security.get("total_alerts", 0))]
        ]

        elements.append(create_table(data))
    else:
        elements.append(Paragraph("Security information unavailable.", normal_style))

    # COST OPTIMIZATION
    elements.append(
        Paragraph("5. Cost Optimization Intelligence", heading_style)
    )

    cost = report.get("cost_optimization", {})

    if "error" not in cost:
        savings = cost.get("savings_scenario", {})

        data = [
            ["Metric", "Value"],
            ["Potential Energy Savings",
             f"{savings.get('potential_savings_kwh', 0):,.2f} kWh"],
            ["Potential Cost Savings",
             f"Rs. {savings.get('potential_savings_rs', 0):,.2f}"],
            ["Potential CO2 Reduction",
             f"{savings.get('potential_co2_reduction_kg', 0):,.2f} kg"]
        ]

        elements.append(create_table(data))
    else:
        elements.append(Paragraph("Cost information unavailable.", normal_style))

    # NASA PREDICTIVE MAINTENANCE
    elements.append(
        Paragraph("6. NASA Predictive Maintenance", heading_style)
    )

    nasa = report.get("nasa_maintenance", {})

    if "error" not in nasa:
        data = [
            ["Metric", "Value"],
            ["Engine Records", str(nasa.get("engine_count", 0))],
            ["Scheduled Maintenance Records",
             str(nasa.get("scheduled_tasks", 0))]
        ]

        elements.append(create_table(data))
    else:
        elements.append(Paragraph("NASA maintenance information unavailable.", normal_style))

    # OVERALL RECOMMENDATIONS
    elements.append(
        Paragraph("7. Overall Facility Recommendations", heading_style)
    )

    recommendations = report.get("recommendations", [])

    if recommendations:
        for index, recommendation in enumerate(recommendations, 1):
            elements.append(
                Paragraph(f"{index}. {recommendation}", normal_style)
            )
            elements.append(Spacer(1, 6))
    else:
        elements.append(
            Paragraph("No recommendations generated.", normal_style)
        )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "Note: Cost savings are estimates based on the selected "
            "savings scenario. Security alerts and simulated maintenance "
            "results should be verified before operational decisions.",
            normal_style
        )
    )

    doc.build(elements)

    return filename


def create_table(data):

    table = Table(data, colWidths=[3 * inch, 2.5 * inch])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    return table
