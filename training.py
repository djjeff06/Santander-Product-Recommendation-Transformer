import numpy as np
import sys
import torch
import torch.nn as nn
import random
from torch.utils.data import TensorDataset, DataLoader
from model import Classifier
from metric import mapk, hrk
import wandb

def training(data_folder, model_name):
    wandb.init(
        project="santander_product_recommendation",
        name=model_name,
        config={
            "epochs": 500,
            "batch_size": 512,
            "lr": 1e-3,
            "embed_dim": 128,
            "num_heads": 4,
            "num_layers": 2,
            "dropout": 0.2
        }
    )

    config = wandb.config

    X_train = np.load(data_folder+"/train/X_train.npy")
    y_train = np.load(data_folder+"/train/y_train.npy")
    padding_mask_train = np.load(data_folder+"/train/padding_mask_train.npy")
    customers_train = np.load(data_folder+"/train/customers_train.npy")
    X_val = np.load(data_folder+"/val/X_val.npy")
    y_val = np.load(data_folder+"/val/y_val.npy")
    padding_mask_val = np.load(data_folder+"/val/padding_mask_val.npy")
    customers_val = np.load(data_folder+"/val/customers_val.npy")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Set random seeds
    random_seed = 15
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    torch.manual_seed(random_seed)
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)

    # Convert numpy arrays to PyTorch tensors
    X_train_tensor = torch.from_numpy(X_train).float()          # (n_customers, n_months, n_features)
    y_train_tensor = torch.from_numpy(y_train).float()          # (n_customers, n_products)
    padding_mask_train_tensor = torch.from_numpy(padding_mask_train).float()  # (n_customers, n_months)

    X_val_tensor = torch.from_numpy(X_val).float()
    y_val_tensor = torch.from_numpy(y_val).float()
    padding_mask_val_tensor = torch.from_numpy(padding_mask_val).float()

    # Create TensorDatasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor, padding_mask_train_tensor)
    val_dataset   = TensorDataset(X_val_tensor, y_val_tensor, padding_mask_val_tensor)

    # Create DataLoaders
    batch_size = 512  # adjust as needed

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = Classifier(
        input_size=X_train.shape[2],
        n_embedding=config.embed_dim,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        num_classes=y_train.shape[1],
        dropout=config.dropout
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-6
    )
    n_epochs = config.epochs

    best_map7 = 0.0

    for epoch in range(n_epochs):
        # -------------------
        # Training
        # -------------------
        model.train()
        train_loss = 0.0
        for X_batch, y_batch, mask_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            mask_batch = mask_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch, padding_mask=mask_batch, device=device)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)

        # -------------------
        # Validation
        # -------------------
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for X_batch, y_batch, mask_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                mask_batch = mask_batch.to(device)

                logits = model(X_batch, padding_mask=mask_batch, device=device)
                loss = criterion(logits, y_batch)
                val_loss += loss.item() * X_batch.size(0)

                # Convert logits to probabilities
                probs = torch.sigmoid(logits).cpu().numpy()
                targets = y_batch.cpu().numpy()

                # Store for ranking metrics
                all_preds.extend(probs)
                all_targets.extend([np.where(t > 0)[0] for t in targets])

        val_loss /= len(val_loader.dataset)

        # Compute MAP@7 and HR@K
        predicted_indices = [np.argsort(p)[::-1] for p in all_preds]  # sort descending
        map7 = mapk(all_targets, predicted_indices, k=7)
        hr7 = hrk(all_targets, predicted_indices, k=7)

        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "MAP@7": map7,
            "HR@7": hr7,
            "learning_rate": optimizer.param_groups[0]['lr']
        })

        print(f"Epoch {epoch+1}/{n_epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"MAP@7: {map7:.4f} | HR@7: {hr7:.4f}")

        # Save model if MAP@7 improves
        if map7 > best_map7:
            best_map7 = map7
            torch.save(model.state_dict(), "models/"+model_name)
            print(f"New best MAP@7: {best_map7:.4f}. Model saved.")

        scheduler.step(map7)

    wandb.finish()

if __name__ == "__main__":
    if not (len(sys.argv) == 3 or len(sys.argv) == 4):
        raise Exception('Include the data path and model_name as argument, e.g., python Q5.py training_set.csv best_model.')
    data_folder = sys.argv[1]
    model_name = sys.argv[2]
    training(data_folder, model_name)




