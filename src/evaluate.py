import pandas as pd
import joblib
from sklearn.metrics import classification_report

df = pd.read_csv("data/processed/processed_dataset.csv")

X = df.drop("Label", axis = 1)
y = df["Label"]

model = joblib.load("models/ids_model.pkl")
scaler = joblib.load("models/scaler.pkl")

X_scaled = scaler.transform(X)

predictions = model.predict(X_scaled)

print("\n Model Performance:\n")
print(classification_report(y, predictions))