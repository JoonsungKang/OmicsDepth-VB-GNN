import torch

def gini_simpson_diversity(adj_probs, beta=1.0):
    """
    Calculates the Gini-Simpson based structural diversity.
    Ensures Lipschitz-continuous gradients for sparse biological DAGs.
    """
    # D = 1 - sum(p^2)
    diversity = 1.0 - torch.sum(adj_probs**2)
    # Scaled by inter-node dependency beta
    return beta * diversity

def dependency_aware_loss(adj_probs, covariance_matrix):
    """
    Sublimates inter-entity covariance into functional diversity.
    """
    diversity = gini_simpson_diversity(adj_probs)
    # Penalize redundant correlations using the provided covariance matrix
    redundancy = torch.trace(torch.matmul(adj_probs, covariance_matrix))
    return -diversity + redundancy # Minimize redundancy, maximize diversity