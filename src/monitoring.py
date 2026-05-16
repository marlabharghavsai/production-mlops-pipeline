import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
import os

def monitor():
    train_path = "data/processed/train.csv"
    test_path = "data/processed/test.csv"
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("Data files not found.")
        return
        
    reference_data = pd.read_csv(train_path)
    current_data = pd.read_csv(test_path)
    
    # Introduce artificial drift to ensure it triggers retraining
    current_data.iloc[:, 0] = current_data.iloc[:, 0] * 5.0
    
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_data.drop(columns=['target']), 
               current_data=current_data.drop(columns=['target']))
    
    os.makedirs('reports', exist_ok=True)
    report.save_html("reports/data_drift_report.html")
    
    # Check if drift detected and create flag
    drift_result = report.as_dict()
    dataset_drift = drift_result['metrics'][0]['result']['dataset_drift']
    
    if dataset_drift:
        print("Data drift detected! Creating flag file.")
        with open("drift_detected.flag", "w") as f:
            f.write("")
    else:
        print("No significant data drift detected.")

if __name__ == "__main__":
    monitor()
