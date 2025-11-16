from preprocessing import preprocess_data 
from model_selection import find_best_k 
from train_gmm import traingmm
from visualize import plot_pca 


df, X_scaled, scaler, encoder = preprocess_data('data/smart_home_energy_consumption_large.csv')  

find_best_k(X_scaled)

gmm = traingmm(X_scaled, 10)

labels = gmm.predict(X_scaled)
plot_pca(X_scaled, labels)

