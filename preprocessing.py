
def preprocess_data(path):
    import pandas as pd 
    import numpy as np
    from sklearn.preprocessing import OneHotEncoder, StandardScaler 
    from sklearn.decomposition import PCA


    df = pd.read_csv(path)

    #print(df.duplicated().sum())
    #print(df.isnull().values.any())
    print(df.shape[0], df.shape[1])
    print(df.info())

    #dropping useless columns 
    df = df.drop(['Home ID', 'Date'], axis=1)

    #Extracting only the hour
    df['Time'] = pd.to_datetime(df['Time'], format = "%H:%M", errors='coerce')
    df['Hour'] = df['Time'].dt.hour
    df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)

    df = df.drop(columns=["Time", "Hour"])  


    #Season encoding0
    season_map = {"Winter":0, "Spring":1, "Summer":2, "Fall":3}
    df["Season_num"] = df["Season"].map(season_map)

    df["Season_sin"] = np.sin(2 * np.pi * df["Season_num"] / 4)
    df["Season_cos"] = np.cos(2 * np.pi * df["Season_num"] / 4)

    df = df.drop(columns=["Season", "Season_num"])

    #OneHotEncoder 3la appliance type or season
    encoder = OneHotEncoder(sparse_output=False, drop=None)
    encoded = encoder.fit_transform(df[["Appliance Type"]])
    encoded_cols = encoder.get_feature_names_out(["Appliance Type"])
    encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=df.index)
    df = df.drop(columns=["Appliance Type"])
    df = pd.concat([df, encoded_df], axis=1)

    #s'assurer si tous les colonnes sont n9iiiiii o numerique 
    assert all(np.issubdtype(dt, np.number) for dt in df.dtypes), "Some columns are not numeric"

    #Normalisation du data en centralization sur moyenne = 0 et variance = 1
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)


    pca = PCA(n_components=2)  # for visualization
    X_pca = pca.fit_transform(X_scaled)

    return df, X_scaled, X_pca, scaler, encoder, pca










