import numpy as np
def preprocess_data(df):
    df.columns = df.columns.str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace = True)
    df.dropna(inplace = True)
    df['Label'] = df['Label'].apply(
        lambda x: 0 if x == "BENIGN" else 1
    )
    X = df.drop("Label", axis = 1)
    y = df["Label"]
    return X, y