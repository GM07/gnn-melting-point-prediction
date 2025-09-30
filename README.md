# 🧪 Melting Point Prediction with Graph Neural Networks (GNNs)

## Overview

This project explores the use of Graph Neural Networks (GNNs) to predict the melting point of organic molecules, as part of the Kaggle 🧪 Melting Point Prediction Challenge. The goal is to model the complex, nonlinear relationships between molecular structure and melting behavior using machine learning.

## Competition Description

Predicting melting points is crucial for drug design, material selection, and process safety, but experimental measurements are often costly or unavailable. The challenge is to build models that generalize across diverse chemical families using group contribution features (subgroup counts representing functional groups).

## Approach

- **Data Loading:** Uses RDKit for molecular processing and PyTorch Geometric for graph data handling.
- **Modeling:** Implements GNN architectures (e.g., Transformer-based and GAT networks) to learn from molecular graphs.
- **Training:** Splits data into train/validation sets, trains the model, and evaluates performance.
- **Prediction:** Generates melting point predictions for the test set and formats results for Kaggle submission.

## Usage

1. **Install dependencies:**  
   ```
   pip install -r requirements.txt
   ```

2. **Run the notebook:**  
   Open main.ipynb for step-by-step code and explanations.

3. **Submission:**  
   The output file submission.csv contains predictions in the required format:
   ```
   id,Tm
   0,350.1
   1,410.2
   ...
   ```

## File Structure

- main.ipynb: Main notebook for data exploration, modeling, and prediction
- src: Source code for dataset handling, model architectures, and training logic
- data: Processed and raw data files
- requirements.txt: Python dependencies
- submission.csv: Example submission file

## References

- [Kaggle Competition Page](https://www.kaggle.com/competitions/melting-point/overview)
