
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA

def preprocess_for_appliance_clustering(path):
    # 1. LOAD DATA
    df = pd.read_csv(path)

    # Convert dates immediately
    df['Date'] = pd.to_datetime(df['Date'])
    df['Time_Obj'] = pd.to_datetime(df['Time'], format='%H:%M').dt.time
     

    # Calculate the total timespan of the data (for frequency calculation)
    total_days = (df['Date'].max() - df['Date'].min()).days + 1
    # 2. AGGREGATION (The Critical Step)
    # We group by Home ID and Appliance Type to create a profile for EACH device
    group_cols = ['Home ID', 'Appliance Type']
    
    # Define aggregation logic
    aggs = {
        'Energy Consumption (kWh)': ['mean', 'std', 'max'], # Energy profile
        'Date': 'count',  # This becomes raw frequency
        'Household Size': 'first' # Static context
    }
    
    df_profile = df.groupby(group_cols).agg(aggs).reset_index()
    
    # Flatten MultiIndex columns
    df_profile.columns = ['_'.join(col).strip() if col[1] else col[0] for col in df_profile.columns]
    
    # Rename for clarity
    df_profile.rename(columns={
        'Energy Consumption (kWh)_mean': 'Avg_Energy',
        'Energy Consumption (kWh)_std': 'Energy_Volatility',
        'Energy Consumption (kWh)_max': 'Max_Energy',
        'Date_count': 'Total_Usages',
        'Household Size_first': 'Household_Size'
    }, inplace=True)
   


    print(df_profile.head(40))
    # Fill NaN std (happens if an appliance was used only once) with 0
    df_profile['Energy_Volatility'] = df_profile['Energy_Volatility'].fillna(0)
    
    # 3. DERIVE FREQUENCY
    # Usages per day
    df_profile['Frequency_Daily'] = df_profile['Total_Usages'] / total_days
    
    # 4. PREPARE X (Features) and y (Labels for validation)
    # We DO NOT include Home ID or Appliance Type in X
    features = ['Avg_Energy', 'Energy_Volatility', 'Frequency_Daily']
    
    X = df_profile[features]
    y = df_profile['Appliance Type'] # Kept aside for coloring plots later
    
    # 5. SCALING
    # Using RobustScaler because energy spikes can be outliers
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 6. PCA (For Visualization Only)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    print(f"Data aggregated. Transformed {len(df)} transactions into {len(df_profile)} unique appliance profiles.")
    
    return X_scaled, X_pca, y, df_profile, scaler, pca


