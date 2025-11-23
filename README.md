# Team 8

## Project Overview

This project is part of our deliverables for the course of Data Science (EE5175) at National Taiwan University.

## Hardware & System Requirements

- GPU: CUDA-enabled GPU with at least 4GB VRAM (required for training)
- CPU: Any modern multi-core processor
- Python: 3.10.12 (ensure dependencies are installed)

> Note: For inference/testing, a GPU is recommended but not strictly required.

## Instructions

1. Download the dataset: https://drive.google.com/drive/folders/17I2ZK4R3ecQX_yjFSCP79T2M7x218h2Q?usp=sharing

2. Install project dependencies: 
   'pip install -r requirements.txt' 
   or ensure all packages listed in requirements.txt are installed in your environment.
   
3. Training a new model using the extracted dataset:
   'python training.py training_data_path model_name'

   Note:
   'training_data_path': path containing training and val folders (e.g., project/dataset)
   'model_name': name of the trained model (no file extension needed) (e.g., best_model)
   
4. For hyperparameter tuning, change the values in model_configs.py.

5. To generate submission file for Kaggle:
   'python generate_predictions.py test_data_path model_name'
   
   Note:
   'test_data_path': path containing test folder (e.g., project/dataset)
   'model_name': name of the trained model (no file extension needed, include path if needed) (e.g., best_model, models/best_model)
