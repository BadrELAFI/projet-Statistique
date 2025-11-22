import pandas as pd
import numpy as np

def cluster_summary(df, labels):
    df_with_labels = df.copy()
    df_with_labels["Cluster"] = labels

    summary = {}

    for cluster in sorted(df_with_labels["Cluster"].unique()):
        cluster_df = df_with_labels[df_with_labels["Cluster"] == cluster]

        # Mean of each numeric column
        mean_values = cluster_df.mean(numeric_only=True).to_dict()

        # For one-hot encoded appliance types
        appliance_cols = [c for c in df.columns if c.startswith("Appliance Type_")]
        top_appliances = cluster_df[appliance_cols].mean().sort_values(ascending=False)

        summary[cluster] = {
            "size": len(cluster_df),
            "means": mean_values,
            "top_appliances": top_appliances
        }

    return summary

def explain_cluster(cluster_id, info):
    size = info["size"]
    means = info["means"]
    top_appl = info["top_appliances"]

    top_appliance = top_appl.index[0].replace("Appliance Type_", "")

    explanation = f"""
Cluster {cluster_id} (n = {size}):

- Dominant appliance type: **{top_appliance}**
- Avg Energy Consumption (log scale): {means.get('Energy_log', 0):.2f}
- Avg Household size: {means.get('Household Size', 0):.2f}
- Avg Temperature: {means.get('Outdoor Temperature (°C)', 0):.2f}°C
- Time-of-day pattern (sin/cos encoded): Key usage around hours with:
    Hour_sin = {means.get('Hour_sin', 0):.2f}
    Hour_cos = {means.get('Hour_cos', 0):.2f}
- Seasonal pattern:
    Season_sin = {means.get('Season_sin', 0):.2f}
    Season_cos = {means.get('Season_cos', 0):.2f}
"""

    # Simple linguistic interpretation
    # (We can make this more advanced if you want!)
    if "AC" in top_appliance or "Air Conditioning" in top_appliance:
        explanation += "\nInterpretation: ❄️ High energy usage during hot periods, likely summer cooling appliances."

    elif "Heater" in top_appliance:
        explanation += "\nInterpretation: 🔥 High energy usage during cold periods, likely heating appliances."

    elif means.get("Energy_log", 0) < 0.5:
        explanation += "\nInterpretation: 🟢 Low energy appliances used regularly."

    elif means.get("Energy_log", 0) > 1.5:
        explanation += "\nInterpretation: 🔴 High energy spikes — heavy-duty appliances."

    return explanation
