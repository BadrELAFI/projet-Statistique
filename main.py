import os
import sys

# Import our custom modules
try:
    from preprocessing import preprocess_for_appliance_clustering
    from model_selection import select_gmm_model
    from train_model import train_gmm, save_gmm_model
    from visualize import visualize_results
except ImportError as e:
    print("❌ Error importing modules. Make sure preprocessing.py, model_selection.py,")
    print("   train_model.py, and visualization.py are in the same folder.")
    print(f"   Details: {e}")
    sys.exit(1)

# ==========================================
# CONFIGURATION
# ==========================================
# Update this to point to your actual CSV file
DATASET_PATH = 'data/smart_home_energy_consumption_large.csv' 
OUTPUT_DIR = 'models'

# PROFESSOR'S NOTE: 
# While we run model selection to generate the BIC plot for the report,
# we default to k=3 based on our visual analysis (Green=Fridge, Blue=TV/Human, Orange=AC/Weather).
# You can change FORCE_K_TO_3 to False if you want to strictly follow the BIC math.
FORCE_K_TO_3 = True 

def main():
    # ---------------------------------------------------------
    # STEP 1: LOAD & PREPROCESS
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("STEP 1: PREPROCESSING & FEATURE ENGINEERING")
    print("="*60)
    
    if not os.path.exists(DATASET_PATH):
        print(f"❌ Error: Dataset not found at '{DATASET_PATH}'")
        return

    # This function aggregates data by appliance and calculates frequency/volatility
    try:
        X_scaled, X_pca, y, df_profile, scaler, pca = preprocess_for_appliance_clustering(DATASET_PATH)
    except Exception as e:
        print(f"❌ Preprocessing failed: {e}")
        return

    # ---------------------------------------------------------
    # STEP 2: MODEL SELECTION (The "Elbow" Method)
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("STEP 2: MODEL SELECTION (BIC/AIC ANALYSIS)")
    print("="*60)
    
    # We run this to generate the Elbow Plot for your report
    best_config = select_gmm_model(X_scaled, k_range=(2, 10))
    
    # DECISION TIME
    if FORCE_K_TO_3:
        print("\n🎓 PROFESSOR OVERRIDE:")
        print(f"   Math suggested k={best_config['k']}, but we are selecting k=3.")
        print("   Reason: Visual separation of Baseload (Fridge), Human-Active (TV), and Climate (AC).")
        final_k = 3
        final_cov = 'full' # 'full' is best for complex shapes like the AC cluster
    else:
        final_k = best_config['k']
        final_cov = best_config['cov']
        
    # ---------------------------------------------------------
    # STEP 3: TRAINING
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print(f"STEP 3: TRAINING FINAL MODEL (k={final_k}, {final_cov})")
    print("="*60)
    
    try:
        gmm = train_gmm(
            X_scaled, 
            n_components=final_k, 
            covariance_type=final_cov,
            n_init=10, # High stability
            verbose=1
        )
    except ValueError as e:
        print(f"❌ Training failed: {e}")
        return

    # ---------------------------------------------------------
    # STEP 4: SAVE ARTIFACTS
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("STEP 4: SAVING MODEL & METADATA")
    print("="*60)
    
    # Prepare metadata for the visualization step
    # We need the scaler to interpret the cluster centers later
    metadata = {
        'scaler': scaler,
        'pca': pca,
        'feature_names': ['Avg_Energy', 'Energy_Volatility', 'Frequency_Daily', 'Household_Size']
    }
    
    model_path, meta_path = save_gmm_model(gmm, metadata, model_dir=OUTPUT_DIR)

    # ---------------------------------------------------------
    # STEP 5: VISUALIZATION & INTERPRETATION
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("STEP 5: VISUALIZATION & REPORT GENERATION")
    print("="*60)
    
    # This generates the Scatter Plot (PCA) and the Heatmap (Interpretation)
    final_df = visualize_results(gmm, X_scaled, X_pca, df_profile, scaler)
    
    # Save the profiled data to CSV so you can open it in Excel if needed
    output_csv = os.path.join(OUTPUT_DIR, 'final_clustered_appliances.csv')
    final_df.to_csv(output_csv, index=False)
    print(f"\n✓ Detailed cluster data saved to: {output_csv}")
    print("\n🎉 PROJECT COMPLETE. Check the plots window and the text report above.")

if __name__ == "__main__":
    main()
