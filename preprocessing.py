


def preprocess_data(path):
    import pandas as pd 
    import numpy as np
    from sklearn.preprocessing import OneHotEncoder, StandardScaler 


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
    df = df.drop(columns=["Time"])


    #OneHotEncoder 3la appliance type or season
    encoder = OneHotEncoder(sparse_output=False, drop=None)
    encoded = encoder.fit_transform(df[["Appliance Type", "Season"]])
    encoded_cols = encoder.get_feature_names_out(["Appliance Type", "Season"])
    encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=df.index)
    df = df.drop(columns=["Appliance Type", "Season"])
    df = pd.concat([df, encoded_df], axis=1)


    #s'assurer si tous les colonnes sont n9iiiiii o numerique 
    assert all(np.issubdtype(dt, np.number) for dt in df.dtypes), "Some columns are not numeric"

    #Normalisation du data en centralization sur moyenne = 0 et variance = 1
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    return df, X_scaled, scaler, encoder










