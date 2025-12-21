import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from model import Classifier
from model_configs import CONFIG
import sys
from torch.utils.data import TensorDataset, DataLoader

def plot_attention_heatmaps(attention_weights_list, num_heads):
        num_layers = len(attention_weights_list)
        fig, axes = plt.subplots(1, num_layers, figsize=(num_layers * 5, 4))
        
        if num_layers == 1: axes = [axes]

        for i, weights in enumerate(attention_weights_list):
            w = weights[0].cpu() 
            w_avg = torch.mean(w, dim=0).numpy()
            
            ax = axes[i]
            sns.heatmap(w_avg, ax=ax, cmap="viridis", square=True)
            ax.set_title(f"Layer {i+1}\n(Avg of {num_heads} heads)")
            ax.set_xlabel("Key (Source)")
            ax.set_ylabel("Query (Target)")

        plt.tight_layout()
        plt.show()

def generate_heatmap(data_folder, model_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_test = np.load(data_folder+"/test/X_test.npy")
    padding_mask_test = np.load(data_folder+"/test/padding_mask_test.npy")
    customers_test = np.load(data_folder+"/test/customers_test.npy")

    X_test_tensor = torch.from_numpy(X_test).float()
    padding_mask_test_tensor = torch.from_numpy(padding_mask_test).float()
    customers_test_tensor = torch.from_numpy(customers_test).to(torch.int32)

    test_dataset = TensorDataset(X_test_tensor, padding_mask_test_tensor, customers_test_tensor)
    batch_size = 128
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model = Classifier(
        input_size=45,
        n_embedding=CONFIG["embed_dim"],
        num_heads=CONFIG["num_heads"],
        num_layers=CONFIG["num_layers"],
        num_classes=24,
        dropout=CONFIG["dropout"]
    ).to(device)
    model.load_state_dict(torch.load(model_name+".pth", map_location=device))
    model.eval()

    with torch.no_grad():
        for X_batch, mask_batch, _ in test_loader:
                X_batch = X_batch.to(device)
                mask_batch = mask_batch.to(device)
                _, attention_list = model(X_batch, padding_mask=mask_batch, device=device)
                break

    print(f"Extracted attention from {len(attention_list)} layers.")
    print(f"Shape of Layer 1 weights: {attention_list[0].shape}") 
    plot_attention_heatmaps(attention_list, CONFIG["num_heads"])

if __name__ == "__main__":
    if not (len(sys.argv) == 3 or len(sys.argv) == 4):
        raise Exception('Include the data path (containing test folder) and model name as argument, e.g., python Q5.py dataset best_model.')
    data_folder = sys.argv[1]
    model_name = sys.argv[2]
    generate_heatmap(data_folder, model_name)