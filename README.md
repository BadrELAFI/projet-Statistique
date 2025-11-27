# Appliance Behavior Clustering using Gaussian Mixture Models

This project applies unsupervised machine learning techniques to analyze household energy consumption data. The goal is to identify distinct patterns of appliance usage based on energy magnitude, volatility, and frequency, rather than relying on manual labeling.

By transforming raw transaction logs into behavioral profiles, the model successfully distinguishes between constant baseload devices, high-power climate control units, and variable human-driven appliances.

## Project Overview

The core objective is to move from transactional data (e.g., "Fridge used 0.2 kWh at 14:00") to behavioral clusters (e.g., "Device A is low-power and highly consistent").

The pipeline utilizes:
* **Data Aggregation:** Grouping logs by Home ID and Appliance Type to create unique device profiles.
* **Feature Engineering:** Calculating Mean Energy, Energy Volatility (Standard Deviation), and Usage Frequency.
* **Clustering:** Using Gaussian Mixture Models (GMM) to handle the elliptical variance in energy data.
* **Visualization:** Using Principal Component Analysis (PCA) to project high-dimensional features into interpretable 2D space.

## Key Findings

The model identified three distinct behavioral categories within the dataset:

1.  **Baseload / Automation (Low Energy, Zero Variance):** Primarily Refrigerators. These devices exhibit highly predictable, low-energy cycling patterns independent of human interaction.
2.  **Human-Active (Medium Energy, High Variance):** Includes TVs, Computers, and Lights. These devices correlate with human presence, showing moderate energy consumption but high variance in usage duration.
3.  **Climate Control (High Energy, Extreme Volatility):** Includes Heaters and Air Conditioning. These are high-wattage devices with usage patterns heavily dependent on external factors like weather, resulting in the highest variance.

## Project Structure

* **main.py**: The entry point. Orchestrates the entire pipeline from data loading to report generation.
* **preprocessing.py**: Handles data cleaning, aggregation, and feature engineering. Converts raw logs into device profiles.
* **model_selection.py**: Uses the Bayesian Information Criterion (BIC) and Akaike Information Criterion (AIC) to mathematically determine the optimal number of clusters.
* **train_model.py**: Handles the robust training and saving of the GMM model, including safety checks for data integrity.
* **visualization.py**: Generates PCA scatter plots and interpretation heatmaps to translate statistical results into human-readable insights.

## Dependencies

To run this project, you will need Python 3.8+ and the following libraries:

* numpy
* pandas
* scikit-learn
* matplotlib
* seaborn
* joblib

You can install them via pip:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn joblib
