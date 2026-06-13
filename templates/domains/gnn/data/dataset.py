"""GNN Dataset — graph data loading for torch_geometric.

Supports:
- In-memory graph datasets (molecular, social networks)
- Batch loading via torch_geometric DataLoader
- Graph classification and node classification tasks
"""

import torch
from torch.utils.data import Dataset
from typing import List, Optional, Callable
import logging

logger = logging.getLogger(__name__)


class GraphDataset(Dataset):
    """Dataset for graph-level tasks using torch_geometric.

    Wraps a list of torch_geometric Data objects for use with
    torch_geometric DataLoader.

    Args:
        graphs: List of torch_geometric.data.Data objects.
        labels: List of graph-level labels.
        transform: Optional transform to apply to each graph.

    Example:
        >>> from torch_geometric.data import Data
        >>> graphs = [Data(x=features, edge_index=edges) for ...]
        >>> dataset = GraphDataset(graphs, labels=[0, 1, 0])
        >>> loader = DataLoader(dataset, batch_size=32)
    """

    def __init__(
        self,
        graphs: List,
        labels: List[int],
        transform: Optional[Callable] = None,
    ):
        assert len(graphs) == len(labels), (
            f"Mismatch: {len(graphs)} graphs vs {len(labels)} labels"
        )
        self.graphs = graphs
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int):
        """Return (graph, label) tuple."""
        graph = self.graphs[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.transform:
            graph = self.transform(graph)

        graph.y = label  # Set graph-level target
        return graph


class NodeClassificationDataset(Dataset):
    """Dataset for node-level tasks on a single large graph.

    Args:
        graph: A single torch_geometric Data object with node features and labels.
        train_mask: Boolean mask for training nodes.
        val_mask: Boolean mask for validation nodes.
        test_mask: Boolean mask for test nodes.

    Note:
        This dataset returns individual node indices. Used with
        mini-batch sampling on a single graph.
    """

    def __init__(self, graph, mask: torch.Tensor):
        self.graph = graph
        self.mask = mask
        self.indices = mask.nonzero(as_tuple=True)[0]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        node_idx = self.indices[idx]
        return {
            "node_idx": node_idx,
            "x": self.graph.x[node_idx],
            "y": self.graph.y[node_idx],
        }
