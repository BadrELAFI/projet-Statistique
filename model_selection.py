from preprocessing import preprocess_data 

def find_best_k(X):
    from sklearn.mixture import GaussianMixture
    import matplotlib.pyplot as plt 

    #pour determiner le nombre ideal de k
    aic = []
    bic = []
    ks = range(1,11)

    for k in ks:
        gmm = GaussianMixture(n_components=k, covariance_type= 'full', random_state= 42)
        gmm.fit(X)
        aic.append(gmm.aic(X))
        bic.append(gmm.bic(X))
        
    plt.plot(ks, aic, marker= 'o', label= 'AIC')
    plt.plot(ks, bic, marker= 'o', label = 'BIC') 
    plt.legend()
    plt.show()







