import os
os.system("python scripts/data_preprocessing.py")
os.system("python scripts/train_model.py")
os.system("python scripts/forecast_utils.py")
print("✅ All steps completed successfully!")
