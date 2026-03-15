import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

from data_loader import load_dataset
from preprocess import preprocess_data
from feature_selection import select_features

def train():
    print("Loading dataset")
    
    df = load_dataset("data/raw")
    
    print("Preprocessing data")
    
    X, y = preprocess_data(df)
    
    print("Selecting features")
    
    X = select_features(X, y, top_k = 20)
    
    #save dataset
    processed_df = X.copy()
    processed_df["Label"] = y
    os.makedirs("data/processed", exist_ok = True)
    processed_df.to_csv("data/processed/processed_dataset.csv", index = False)
    
    print("Saved dataset")
    
    #split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
    
    #scale features
    scaler = StandardScaler()
    
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print("Training model")
    
    model = RandomForestClassifier(n_estimators = 100, max_depth=10, random_state = 42, n_jobs = -1)
    model.fit(X_train, y_train)
    os.makedirs("models", exist_ok = True)
    joblib.dump(model, "models/ids_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    
    with open("models/features.json", "w") as f:
        json.dump(list(X.columns), f)
    
    print("Model Saved")
    
    y_pred = model.predict(X_test)
    print("\n Model Performance:\n")
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    train()