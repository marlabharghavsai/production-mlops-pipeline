import os

def check_and_retrain():
    flag_file = "drift_detected.flag"
    if os.path.exists(flag_file):
        print("Drift detected flag found. Triggering retraining...")
        # Remove the flag after acknowledging
        os.remove(flag_file)
        
        # Trigger training
        ret_code = os.system("python src/train.py")
        if ret_code == 0:
            print("Retraining completed successfully.")
        else:
            print("Retraining failed.")
    else:
        print("No drift detected flag. Skipping retraining.")

if __name__ == "__main__":
    check_and_retrain()
