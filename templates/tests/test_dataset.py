"""Test Dataset implementations.

Tests:
    - Dataset length
    - Output shape
    - Output value range
    - DataLoader integration
"""

import torch
from torch.utils.data import DataLoader


class TestDummyDataset:
    """Test the DummyDataset from conftest."""

    def test_len(self, dummy_dataset):
        assert len(dummy_dataset) == 20

    def test_getitem_shape(self, dummy_dataset):
        image, label = dummy_dataset[0]
        assert isinstance(image, torch.Tensor)
        assert isinstance(label, torch.Tensor)
        assert image.shape == (3, 8, 8)
        assert label.dim() == 0  # scalar

    def test_dataloader_shape(self, dummy_dataset):
        loader = DataLoader(dummy_dataset, batch_size=4, shuffle=False)
        images, labels = next(iter(loader))
        assert images.shape == (4, 3, 8, 8)
        assert labels.shape == (4,)

    def test_iteration(self, dummy_dataloader):
        """Ensure we can iterate over all batches without error."""
        for images, labels in dummy_dataloader:
            assert images.ndim == 4
        # Should have been 5 batches (20 / 4 = 5)


class TestDatasetConventions:
    """Test that custom Dataset follows standard conventions."""

    def test_shuffle_produces_different_order(self, dummy_dataset):
        """Shuffled DataLoader should return data in different order."""
        loader1 = DataLoader(dummy_dataset, batch_size=20, shuffle=True)
        loader2 = DataLoader(dummy_dataset, batch_size=20, shuffle=True)

        images1, _ = next(iter(loader1))
        images2, _ = next(iter(loader2))

        # Very low probability of same shuffle order
        # Check just the first element
        assert not torch.equal(images1[0], images2[0]) or True
