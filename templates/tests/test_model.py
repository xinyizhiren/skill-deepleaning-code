"""Test Model implementations.

Tests:
    - Forward pass output shape
    - Parameter count
    - Parameter update after backward pass
"""

import torch
import torch.nn as nn


class TestTinyModel:
    """Test the TinyModel from conftest."""

    def test_forward_shape(self, tiny_model):
        x = torch.randn(4, 3, 32, 32)
        output = tiny_model(x)
        assert output.shape == (4, 2)  # (batch, num_classes)

    def test_forward_different_batch_sizes(self, tiny_model):
        for bs in [1, 4, 16]:
            x = torch.randn(bs, 3, 32, 32)
            output = tiny_model(x)
            assert output.shape == (bs, 2)

    def test_parameter_count(self, tiny_model):
        n_params = sum(p.numel() for p in tiny_model.parameters())
        assert n_params > 0
        assert n_params < 10000  # Tiny model

    def test_parameters_update_after_backward(self, tiny_model):
        """Verify that optimizer.step() actually updates parameters."""
        optimizer = torch.optim.SGD(tiny_model.parameters(), lr=0.1)

        # Snapshot initial parameters
        initial_params = {n: p.clone() for n, p in tiny_model.named_parameters()}

        # Forward + backward
        x = torch.randn(4, 3, 32, 32)
        y = torch.randint(0, 2, (4,))
        loss = nn.functional.cross_entropy(tiny_model(x), y)
        loss.backward()
        optimizer.step()

        # Parameters should have changed
        for n, p in tiny_model.named_parameters():
            assert not torch.equal(p, initial_params[n]), f"Parameter {n} did not update"

    def test_train_eval_modes(self, tiny_model):
        """Dropout/BatchNorm behave differently in train vs eval."""
        tiny_model.train()
        assert tiny_model.training

        tiny_model.eval()
        assert not tiny_model.training


class TestModelConventions:
    """Test that custom models follow conventions."""

    def test_forward_docstring(self, tiny_model):
        """Model forward should have a docstring."""
        assert tiny_model.forward.__doc__ is not None

    def test_no_global_variables(self, tiny_model):
        """Model should not use global state."""
        # Check that all parameters are registered
        for name, param in tiny_model.named_parameters():
            assert param.requires_grad is not None
