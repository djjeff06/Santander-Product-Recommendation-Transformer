import sys
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
from model import Classifier
from model_configs import CONFIG

def generate_predictions(data_folder, model_name):
    PRODUCT_COLS = ['ind_ahor_fin_ult1',
                    'ind_aval_fin_ult1',
                    'ind_cco_fin_ult1',
                    'ind_cder_fin_ult1',
                    'ind_cno_fin_ult1',
                    'ind_ctju_fin_ult1',
                    'ind_ctma_fin_ult1',
                    'ind_ctop_fin_ult1',
                    'ind_ctpp_fin_ult1',
                    'ind_deco_fin_ult1',
                    'ind_deme_fin_ult1',
                    'ind_dela_fin_ult1',
                    'ind_ecue_fin_ult1',
                    'ind_fond_fin_ult1',
                    'ind_hip_fin_ult1',
                    'ind_plan_fin_ult1',
                    'ind_pres_fin_ult1',
                    'ind_reca_fin_ult1',
                    'ind_tjcr_fin_ult1',
                    'ind_valo_fin_ult1',
                    'ind_viv_fin_ult1',
                    'ind_nomina_ult1',
                    'ind_nom_pens_ult1',
                    'ind_recibo_ult1']

    X_test = np.load(data_folder+"/test/X_test.npy")
    padding_mask_test = np.load(data_folder+"/test/padding_mask_test.npy")
    customers_test = np.load(data_folder+"/test/customers_test.npy")

    X_test_tensor = torch.from_numpy(X_test).float()
    padding_mask_test_tensor = torch.from_numpy(padding_mask_test).float()
    customers_test_tensor = torch.from_numpy(customers_test).to(torch.int32)

    test_dataset = TensorDataset(X_test_tensor, padding_mask_test_tensor, customers_test_tensor)
    batch_size = 128
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Classifier(
        input_size=X_test.shape[2],
        n_embedding=CONFIG["embed_dim"],
        num_heads=CONFIG["num_heads"],
        num_layers=CONFIG["num_layers"],
        num_classes=24,
        dropout=CONFIG["dropout"]
    ).to(device)

    model.load_state_dict(torch.load(model_name+".pth", map_location=device))

    model.eval()
    submission_rows = []

    with torch.no_grad():
        for X_batch, mask_batch, customers_batch in test_loader:
            X_batch = X_batch.to(device)
            mask_batch = mask_batch.to(device)
            
            logits, _ = model(X_batch, padding_mask=mask_batch, device=device)
            probs = logits
            
            # Get top products
            topk = 7
            top_indices = torch.topk(probs, k=topk, dim=1).indices.cpu().numpy()
            customers_batch = customers_batch.cpu().numpy()
            
            for cust_id, prod_indices in zip(customers_batch, top_indices):
                prod_labels = [PRODUCT_COLS[i] for i in prod_indices]
                submission_rows.append({
                    "ncodpers": cust_id,
                    "added_products": " ".join(prod_labels)
                })

    # Convert to DataFrame and save
    submission_df = pd.DataFrame(submission_rows)
    submission_df.to_csv("submission.csv", index=False)
    print("Submission file saved: submission.csv")

if __name__ == "__main__":
    if not (len(sys.argv) == 3 or len(sys.argv) == 4):
        raise Exception('Include the data path (containing test folder) and model name as argument, e.g., python Q5.py dataset best_model.')
    data_folder = sys.argv[1]
    model_name = sys.argv[2]
    generate_predictions(data_folder, model_name)