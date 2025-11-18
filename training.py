import numpy as np
import sys
import torch

def training(data_folder, model_name):
    X = np.loadtxt(data_folder, delimiter=',')

if __name__ == "__main__":
    if not (len(sys.argv) == 3 or len(sys.argv) == 4):
        raise Exception('Include the data path and model_name as argument, e.g., python Q5.py training_set.csv best_model.')
    data_folder = sys.argv[1]
    model_name = sys.argv[2]
    training(data_folder, model_name)




