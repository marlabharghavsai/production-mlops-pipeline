import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

def train():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    
    experiment_name = "churn-prediction"
    mlflow.set_experiment(experiment_name)
    
    train_path = "data/processed/train.csv"
    test_path = "data/processed/test.csv"
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("Processed data not found. Please run data processing first.")
        return
        
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    X_train = train_df.drop(columns=['target'])
    y_train = train_df['target']
    
    X_test = test_df.drop(columns=['target'])
    y_test = test_df['target']
    
    hyperparams_list = [
        {"n_estimators": 50, "max_depth": 5},
        {"n_estimators": 100, "max_depth": 10},
        {"n_estimators": 150, "max_depth": 15}
    ]
    
    best_f1 = -1
    best_run_id = None
    
    for params in hyperparams_list:
        with mlflow.start_run():
            clf = RandomForestClassifier(**params, random_state=42)
            clf.fit(X_train, y_train)
            
            y_pred = clf.predict(X_test)
            
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            mlflow.log_params(params)
            mlflow.log_metrics({"accuracy": acc, "f1_score": f1})
            
            mlflow.sklearn.log_model(clf, "model")
            
            if f1 > best_f1:
                best_f1 = f1
                best_run_id = mlflow.active_run().info.run_id
                
    # Register the best model
    client = MlflowClient()
    model_name = "production-model"
    model_uri = f"runs:/{best_run_id}/model"
    
    # Create or get registered model
    try:
        client.create_registered_model(model_name)
    except Exception as e:
        pass # Model already exists
        
    model_version = client.create_model_version(
        name=model_name,
        source=model_uri,
        run_id=best_run_id
    )
    
    # Transition to Production
    client.transition_model_version_stage(
        name=model_name,
        version=model_version.version,
        stage="Production"
    )
    
    print(f"Training complete. Best model registered with version {model_version.version} in Production stage.")

if __name__ == "__main__":
    train()
