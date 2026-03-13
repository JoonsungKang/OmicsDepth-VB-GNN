import pandas as pd
import torch

def load_demo_data():
    # Path to the synthetic processed data
    df = pd.read_csv('data/processed/demo_data.csv')
    # Convert features to tensor (excluding ID and Diagnosis)
    features = df.iloc[:, 1:-1].values
    return torch.tensor(features, dtype=torch.float32)

# Now your run_ad_inference can use this:
data = load_demo_data()
print(f"Loaded demo data with shape: {data.shape}")