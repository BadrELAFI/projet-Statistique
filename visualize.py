def plot_pca(X, labels):
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    
    pca = PCA(n_components=10)
    reduced = pca.fit_transform(X)

    plt.scatter(reduced[:,0], reduced[:,1], c=labels, s=5, cmap='viridis')
    plt.show()
