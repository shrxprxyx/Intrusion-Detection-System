import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def select_features(X, y, top_k = 20):
    print("Selecting features using Random Forest...")
    model = RandomForestClassifier(n_estimators = 100, random_state = 42)
    #model.fit(X, y)
    
    sample_size = 200000
    sample_X = X.sample(n = sample_size, random_state = 42)
    sample_y = y.loc[sample_X.index]
    model.fit(sample_X, sample_y)
    
    importances = model.feature_importances_
    feature_importance = pd.DataFrame({
        "feature": X.columns,
        "importance": importances
    })
    
    feature_importance.sort_values(by = "importance", ascending = False)
    print("\nTop Features:\n")
    print(feature_importance.head(top_k))
    
    selected_features = feature_importance.head(top_k)["feature"]
    return X[selected_features]
    