
def traingmm(X, k):
    from sklearn.mixture import GaussianMixture
    import joblib

    gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=42)
    gmm.fit(X)

    joblib.dump(gmm, "models/gmm.pkl")

    return gmm
