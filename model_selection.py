import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
import warnings

def select_gmm_model(X, k_range=(2, 10)):
    """
    Fits GMMs for various k and covariance types.
    Plots BIC and AIC to help identify the optimal number of clusters.
    """
    print(f"Starting Model Selection on {X.shape[0]} samples...")
    print(f"Testing k={k_range[0]} to k={k_range[1]}...")
    
    cov_types = ['spherical', 'tied', 'diag', 'full']
    ks = range(k_range[0], k_range[1] + 1)
    
    # Dictionaries to store results (using NaN for failures)
    bic_results = {ct: [] for ct in cov_types}
    aic_results = {ct: [] for ct in cov_types}
    
    best_bic = np.inf
    best_config = None
    
    # 1. ITERATE AND TRAIN
    for cov_type in cov_types:
        for k in ks:
            try:
                # n_init=10 is CRITICAL for stability. Do not lower this.
                gmm = GaussianMixture(
                    n_components=k,
                    covariance_type=cov_type,
                    n_init=10,       
                    random_state=42, 
                    max_iter=500
                )
                gmm.fit(X)
                
                # Store metrics
                bic = gmm.bic(X)
                aic = gmm.aic(X)
                
                bic_results[cov_type].append(bic)
                aic_results[cov_type].append(aic)
                
                # Track global minimum
                if bic < best_bic:
                    best_bic = bic
                    best_config = {'k': k, 'cov': cov_type}
                    
            except Exception as e:
                print(f"⚠ Failed: k={k}, cov={cov_type} - {e}")
                bic_results[cov_type].append(np.nan)
                aic_results[cov_type].append(np.nan)

    # 2. VISUALIZATION (Dual Plot: BIC and AIC)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    markers = {'spherical': 'o', 'tied': 's', 'diag': '^', 'full': 'D'}
    colors = {'spherical': 'gray', 'tied': 'blue', 'diag': 'green', 'full': 'red'}
    
    # Plot BIC
    for cov_type in cov_types:
        ax1.plot(ks, bic_results[cov_type], 
                 marker=markers[cov_type], color=colors[cov_type], 
                 label=f'{cov_type}', alpha=0.8)
    
    ax1.set_title('BIC Score (Bayesian Information Criterion)\nLower is Better (Penalizes Complexity)')
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('BIC Score')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()
    
    # Plot AIC
    for cov_type in cov_types:
        ax2.plot(ks, aic_results[cov_type], 
                 marker=markers[cov_type], color=colors[cov_type], 
                 label=f'{cov_type}', alpha=0.8)
        
    ax2.set_title('AIC Score (Akaike Information Criterion)\nLower is Better (Focuses on Fit)')
    ax2.set_xlabel('Number of Clusters (k)')
    ax2.set_ylabel('AIC Score')
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.show()
    
    # 3. ANALYSIS & WARNINGS
    print("\nMODEL SELECTION REPORT:")
    print("-" * 30)
    print(f"🏆 Mathematical Best: k={best_config['k']} with '{best_config['cov']}' covariance.")
    
    # Check for Edge Cases (Issue 5 from Critique)
    if best_config['k'] == k_range[1]:
        print(f"⚠ WARNING: The best k is the maximum tested ({k_range[1]}).")
        print("   Consider increasing the range (e.g., k_range=(2, 15)).")
        
    # Check for Complexity Overkill
    if best_config['cov'] == 'full':
        diag_score = min([b for b, c in zip(bic_results['diag'], ks) if c == best_config['k']], default=np.inf)
        if (diag_score - best_bic) < (0.05 * best_bic):
             print(f"💡 TIP: 'full' covariance is best, but 'diag' is very close.")
             print(f"   If your dataset is small, 'diag' might be safer to prevent overfitting.")
    
    print("-" * 30)
    print("Next Step: Update 'main.py' to train with this configuration.")
    
    return best_config
