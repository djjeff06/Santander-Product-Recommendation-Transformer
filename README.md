# Team 8

## Project Overview

This project is part of our deliverables for the course of Data Science (EE5175) at National Taiwan University.

## Hardware & System Requirements

- GPU: CUDA-enabled GPU with at least 4GB VRAM (required for training)
- CPU: Any modern multi-core processor
- Python: 3.10.12 (ensure dependencies are installed)

> Note: For inference/testing, a GPU is recommended but not strictly required.

## Instructions

1. Open a terminal and navigate to the project directory.

2. Install project dependencies: 
   'pip install -r requirements.txt' 
   or ensure all packages listed in requirements.txt are installed in your environment.
   
3. Training a new model using the extracted dataset:
   'python training.py training_data_path model_name'

   Note:
   'training_data_path': path containing training set (in csv format)
   'model_name': name of the trained model (no file extension needed)
