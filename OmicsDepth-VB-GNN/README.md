# Omics-Depth Variational GNN for Alzheimer’s Disease

Official repository for: **"Transcending Sample Scale via Omics-Depth: A Variational Bayesian Framework for Deciphering Causal Pathologies in Alzheimer’s Disease"**

## Overview
This framework synergizes Knowledge-driven DAGs with Data-driven GNNs to identify high-fidelity causal hubs in AD, focusing on the **Succinate-Tau feedback loop**.

## Directory Structure
- `models/`: VB-GNN architecture and Gini-Simpson loss.
- `scripts/`: Benchmarking and AD causal discovery logic.
- `notebooks/`: Visualization of the Succinate-Tau axis (Figure 4).

## Data Access
ROSMAP/MSBB datasets are available via Synapse:
- ROSMAP: [doi:10.7303/syn3219045](https://doi.org/10.7303/syn3219045)
- MSBB: [doi:10.7303/syn3159438](https://doi.org/10.7303/syn3159438)

## Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Run benchmark: `python scripts/train_benchmark.py`
3. Run AD discovery: `python scripts/causal_inference_ad.py`