import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import great_expectations as gx
import json
import os

def validate_data(df):
    ge_df = gx.from_pandas(df)
    ge_df.expect_column_to_exist("target")
    ge_df.expect_column_values_to_not_be_null("target")
    results = ge_df.validate()
    
    out_dir = "great_expectations/uncommitted/validations/train_suite"
    os.makedirs(out_dir, exist_ok=True)
    
    with open(f"{out_dir}/results.json", "w") as f:
        json.dump(results.to_json_dict(), f)
    print("Data validation complete. Report saved.")

def process_data():
    raw_path = "data/raw/dataset.csv"
    if not os.path.exists(raw_path):
        print(f"Raw data not found at {raw_path}")
        return
        
    df = pd.read_csv(raw_path)
    
    # Validate data
    validate_data(df)
    
    # Process data
    X = df.drop(columns=['target'])
    y = df['target']
    
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    os.makedirs('data/processed', exist_ok=True)
    train_df.to_csv('data/processed/train.csv', index=False)
    test_df.to_csv('data/processed/test.csv', index=False)
    
    print("Data processing complete. Train/test sets saved in data/processed/")

if __name__ == "__main__":
    process_data()
