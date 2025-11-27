import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def plot_pca_clusters(X_pca, labels, appliance_types, title="GMM Appliance Clusters"):
    """
    Plots the 2D PCA projection of the data, colored by Cluster.
    Includes Jitter to visualize density better.
    """
    plt.figure(figsize=(12, 8))
    
    # 1. Add Jitter (Random Noise) to spread out overlapping points
    # This helps see if 100 fridges are stacked on one pixel
    rng = np.random.RandomState(42)
    jitter_x = rng.normal(0, 0.05, size=X_pca.shape[0])
    jitter_y = rng.normal(0, 0.05, size=X_pca.shape[0])
    
    # 2. Handle Logic for Style (Critique Point 5)
    # If too many appliance types, turn off shape distinction to prevent clutter
    use_style = 'Appliance'
    if len(np.unique(appliance_types)) > 12:
        use_style = None 

    plot_df = pd.DataFrame({
        'PC1': X_pca[:, 0] + jitter_x,
        'PC2': X_pca[:, 1] + jitter_y,
        'Cluster': labels,
        'Appliance': appliance_types
    })
    
    # Plot
    sns.scatterplot(
        data=plot_df,
        x='PC1', 
        y='PC2', 
        hue='Cluster', 
        style=use_style, 
        palette='tab10', 
        s=100,              
        alpha=0.7 
    )
    
    plt.title(title, fontsize=15)
    plt.xlabel("Principal Component 1 (Energy Magnitude)", fontsize=12)
    plt.ylabel("Principal Component 2 (Usage Pattern)", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_cluster_profiles(df_profile, numeric_cols):
    """
    Creates a heatmap showing the characteristics of each cluster.
    """
    # Group by cluster and calculate mean
    cluster_means = df_profile.groupby('Cluster')[numeric_cols].mean()
    
    # MATH FIX (Critique Point 3): Prevent Division by Zero
    # If a feature is constant (max == min), denominator is 0.
    denominator = (cluster_means.max() - cluster_means.min())
    denominator = denominator.replace(0, 1) # Safety replacement
    
    # Normalize for color scaling
    heatmap_data = (cluster_means - cluster_means.min()) / denominator
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(heatmap_data, annot=cluster_means, fmt='.2f', cmap='RdYlBu_r', linewidths=.5)
    plt.title('Cluster Interpretability (Real Values)', fontsize=15)
    plt.ylabel('Cluster ID')
    plt.show()
    
    return cluster_means

def visualize_results(gmm, X_scaled, X_pca, df_profile_input, scaler):
    """
    Master function to coordinate all visualizations.
    """
    # COPY DATA (Critique Point 4) - Avoid modifying original dataframe
    df_profile = df_profile_input.copy()
    
    print("\nVisualizing Results...")
    
    # ROBUST COLUMN NAME CHECK (Critique Point 2)
    if "Appliance Type" not in df_profile.columns:
        if "Appliance_Type" in df_profile.columns:
            df_profile["Appliance Type"] = df_profile["Appliance_Type"]
        else:
            # Last resort fallback if column is missing
            print("⚠ Warning: 'Appliance Type' column not found. Visualization labels might be missing.")
            df_profile["Appliance Type"] = "Unknown"

    # 1. ASSIGN CLUSTERS
    labels = gmm.predict(X_scaled)
    df_profile['Cluster'] = labels
    
    # 2. SCATTER PLOT
    plot_pca_clusters(X_pca, labels, df_profile['Appliance Type'])
    
    # 3. INTERPRETATION HEATMAP
    # Dynamic feature selection based on what's actually in the dataframe
    potential_features = ['Avg_Energy', 'Energy_Volatility', 'Frequency_Daily', 'Household_Size']
    features = [f for f in potential_features if f in df_profile.columns]
    
    cluster_means = plot_cluster_profiles(df_profile, features)
    
    # 4. TEXT REPORT
    print("\n" + "="*50)
    print("CLUSTER INTERPRETATION REPORT")
    print("="*50)
    
    for cluster_id in sorted(df_profile['Cluster'].unique()):
        print(f"\n[Cluster {cluster_id}]")
        
        appliances_in_cluster = df_profile[df_profile['Cluster'] == cluster_id]['Appliance Type'].value_counts()
        top_appliances = appliances_in_cluster.head(3).index.tolist()
        total_types = appliances_in_cluster.count() # (Critique Point 7)
        
        stats = cluster_means.loc[cluster_id]
        
        print(f"  • Avg Energy: {stats.get('Avg_Energy', 0):.2f} kWh")
        if 'Frequency_Daily' in stats:
            print(f"  • Frequency:  {stats['Frequency_Daily']:.2f} uses/day")
            
        print(f"  • Dominant: {', '.join(top_appliances)}")
        if total_types > 3:
            print(f"  • (+ {total_types - 3} other types)")
            
        print(f"  • Total Devices: {len(df_profile[df_profile['Cluster'] == cluster_id])}")

    return df_profile
