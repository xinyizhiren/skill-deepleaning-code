"""GNN Models — GCN/GAT/GIN for graph-level and node-level tasks.

Supports:
- Graph classification (readout → classifier)
- Node classification (per-node predictions)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class GNN(nn.Module):
    """General GNN model with configurable convolution layers.

    Supports: GCN, GAT, GIN convolutions via torch_geometric.

    Args:
        in_channels: Number of input node features.
        hidden_channels: Hidden dimension.
        out_channels: Output dimension (num_classes for classification).
        num_layers: Number of message-passing layers.
        conv_type: "gcn", "gat", or "gin".
        dropout: Dropout rate.
        task: "graph" for graph-level, "node" for node-level tasks.
        heads: Number of attention heads (GAT only).

    Example:
        >>> model = GNN(in_channels=7, hidden_channels=64, out_channels=2,
        ...             conv_type="gcn", task="graph")
        >>> logits = model(data.x, data.edge_index, data.batch)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 2,
        num_layers: int = 3,
        conv_type: str = "gcn",
        dropout: float = 0.5,
        task: str = "graph",
        heads: int = 4,
    ):
        super().__init__()
        self.conv_type = conv_type
        self.task = task
        self.dropout_rate = dropout

        # Build convolution layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            out_dim = hidden_channels

            if conv_type == "gcn":
                from torch_geometric.nn import GCNConv
                self.convs.append(GCNConv(in_dim, out_dim))
            elif conv_type == "gat":
                from torch_geometric.nn import GATConv
                self.convs.append(GATConv(in_dim, out_dim // heads, heads=heads))
            elif conv_type == "gin":
                from torch_geometric.nn import GINConv
                mlp = nn.Sequential(
                    nn.Linear(in_dim, out_dim),
                    nn.ReLU(),
                    nn.Linear(out_dim, out_dim),
                )
                self.convs.append(GINConv(mlp))
            else:
                raise ValueError(f"Unknown conv_type: {conv_type}")

            self.norms.append(nn.BatchNorm1d(out_dim))

        # Readout
        if task == "graph":
            self.classifier = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, out_channels),
            )
        else:
            self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features, shape (N, in_channels).
            edge_index: Edge index, shape (2, E).
            batch: Batch vector for graph-level tasks, shape (N,).

        Returns:
            Logits: (num_graphs, out_channels) for graph tasks,
                    (N, out_channels) for node tasks.
        """
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)

        if self.task == "graph":
            # Global mean pooling
            from torch_geometric.nn import global_mean_pool
            x = global_mean_pool(x, batch)
        elif self.task == "node":
            pass  # Already per-node

        return self.classifier(x)
