
def find_best_k(X):
    from sklearn.mixture import GaussianMixture
    import matplotlib.pyplot as plt
    import numpy as np

    aic = []
    bic = []
    ks = range(1, 11)

    for k in ks:
        gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=42)
        gmm.fit(X)
        aic.append(gmm.aic(X))
        bic.append(gmm.bic(X))

    plt.figure(figsize=(8, 5))
    plt.plot(ks, aic, marker='o', label='AIC')
    plt.plot(ks, bic, marker='o', label='BIC')
    plt.xlabel("Number of Components k")
    plt.ylabel("Score")
    plt.title("GMM Model Selection Using AIC/BIC")
    plt.grid(True)
    plt.legend()
    plt.show()

    # Return best k according to BIC
    best_k = ks[np.argmin(bic)]
    print(f"Best number of components (k) according to BIC = {best_k}")

    return best_k





