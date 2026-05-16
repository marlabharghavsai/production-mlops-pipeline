import pandas as pd
from src.data_processing import validate_data

def test_validate_data():
    df = pd.DataFrame({'feature1': [1, 2], 'target': [0, 1]})
    
    # Just check if it runs without error and generates results
    try:
        validate_data(df)
        success = True
    except Exception:
        success = False
        
    assert success
