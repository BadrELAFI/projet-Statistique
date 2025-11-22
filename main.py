from preprocessing import preprocess_data
from model_selection import find_best_k
from train_gmm import traingmm
from visualize import plot_pca
from interpretation import cluster_summary, explain_cluster


# 1. Preprocess
df, X_scaled, X_pca, scaler, encoder, pca = preprocess_data('data/smart_home_energy_consumption_large.csv')

# 2. Find best number of clusters using AIC/BIC
best_k = find_best_k(X_pca)   
# 3. Train GMM using best_k and PCA data
gmm = traingmm(X_pca, best_k)

# 4. Predict cluster labels
labels = gmm.predict(X_pca)

# 5. Visualize PCA clusters
plot_pca(X_pca, labels)

# You already have df and labels
summary = cluster_summary(df, labels)

for cluster_id, info in summary.items():
    print(explain_cluster(cluster_id, info))


