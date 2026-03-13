# models/__init__.py
"""
Variational Bayesian GNN Package for Causal Discovery
"""

from .vb_gnn_layer import VariationalEdgeLayer
from .structural_diversity import gini_simpson_diversity, dependency_aware_loss

# Package-level metadata
__version__ = "1.0.0"
__author__ = "Joonsung Kang"

# Define what is accessible when using 'from models import *'
__all__ = [
    'VariationalEdgeLayer',
    'gini_simpson_diversity',
    'dependency_aware_loss'
]