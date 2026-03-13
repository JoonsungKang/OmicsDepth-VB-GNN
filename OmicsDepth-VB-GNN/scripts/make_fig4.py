import matplotlib.pyplot as plt
import networkx as nx
import os

# Create figures directory
os.makedirs('figures', exist_ok=True)

# Define biological entities and causal relations
nodes = {
    'Succinate': 'Mitochondrial\nSuccinate',
    'H3K27ac': 'Epigenetic\nModulation\n(H3K27ac)',
    'MAPT': 'MAPT (Tau)\nExpression',
    'Tau_Agg': 'Tau\nAggregation',
    'Mito_Dys': 'Mitochondrial\nDysfunction'
}

edges = [
    ('Succinate', 'H3K27ac', 0.85),
    ('H3K27ac', 'MAPT', 0.72),
    ('MAPT', 'Tau_Agg', 0.95),
    ('Tau_Agg', 'Mito_Dys', 0.68),
    ('Mito_Dys', 'Succinate', 0.55) # Feedback connection
]

# Initialize directed graph
G = nx.DiGraph()
for u, v, w in edges:
    G.add_edge(u, v, weight=w)

plt.figure(figsize=(12, 10))
pos = nx.circular_layout(G)

# Draw Nodes
nx.draw_networkx_nodes(G, pos, node_size=8500, node_color='#E6E6FA', 
                       edgecolors='#191970', linewidths=2)
nx.draw_networkx_labels(G, pos, labels=nodes, font_size=10, font_weight='bold')

# Draw Edges with varying thickness based on causal weight
for u, v, d in G.edges(data=True):
    nx.draw_networkx_edges(G, pos, edgelist=[(u, v)],
                           width=d['weight'] * 10, edge_color='firebrick',
                           arrowstyle='-|>', arrowsize=40,
                           connectionstyle='arc3,rad=0.15', alpha=0.8)

plt.title("Figure 4 | Resolved Pathological Causal Feedback Loop in AD", 
          fontsize=16, fontweight='bold', pad=20)
plt.axis('off')
plt.tight_layout()

plt.savefig('figures/fig4_causal_loop.png', dpi=300, bbox_inches='tight')
print("Saved: figures/fig4_causal_loop.png")