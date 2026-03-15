import pandas as pd
import glob

def load_dataset(path):
    files = glob.glob(path + "/*.csv")
    df_list = []
    for i in files:
        df = pd.read_csv(i)
        df_list.append(df)
        
    dataset = pd.concat(df_list, ignore_index = True)
    print("Combined dataset shape:", dataset.shape)
    return dataset
        