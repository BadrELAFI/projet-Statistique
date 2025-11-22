def plot_pca(X_pca, labels):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, s=8, cmap='viridis')
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("GMM Clusters (PCA Projection)")
    plt.colorbar()
    plt.show()
