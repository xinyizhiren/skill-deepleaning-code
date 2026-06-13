"""Audio spectrogram augmentation — SpecAugment-style transforms.

Provides:
- TimeMasking: Mask consecutive time steps
- FrequencyMasking: Mask consecutive frequency bins
- SpecAugment: Combined time + frequency masking
"""

import torch
import torch.nn as nn
from typing import Optional


class TimeMasking(nn.Module):
    """Mask consecutive time steps in a spectrogram.

    Args:
        max_mask_ratio: Maximum fraction of time steps to mask.
        num_masks: Number of time masks to apply.
    """

    def __init__(self, max_mask_ratio: float = 0.2, num_masks: int = 2):
        super().__init__()
        self.max_mask_ratio = max_mask_ratio
        self.num_masks = num_masks

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """Apply time masking.

        Args:
            spec: (C, F, T) mel spectrogram.

        Returns:
            Masked spectrogram.
        """
        _, freq_bins, time_steps = spec.shape
        max_mask_len = int(time_steps * self.max_mask_ratio)

        for _ in range(self.num_masks):
            t = torch.randint(0, max(1, time_steps - max_mask_len + 1), (1,)).item()
            mask_len = torch.randint(1, max_mask_len + 1, (1,)).item()
            spec[:, :, t : t + mask_len] = spec.mean()
        return spec


class FrequencyMasking(nn.Module):
    """Mask consecutive frequency bins in a spectrogram.

    Args:
        max_mask_ratio: Maximum fraction of frequency bins to mask.
        num_masks: Number of frequency masks to apply.
    """

    def __init__(self, max_mask_ratio: float = 0.2, num_masks: int = 2):
        super().__init__()
        self.max_mask_ratio = max_mask_ratio
        self.num_masks = num_masks

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """Apply frequency masking.

        Args:
            spec: (C, F, T) mel spectrogram.

        Returns:
            Masked spectrogram.
        """
        _, freq_bins, time_steps = spec.shape
        max_mask_len = int(freq_bins * self.max_mask_ratio)

        for _ in range(self.num_masks):
            f = torch.randint(0, max(1, freq_bins - max_mask_len + 1), (1,)).item()
            mask_len = torch.randint(1, max_mask_len + 1, (1,)).item()
            spec[:, f : f + mask_len, :] = spec.mean()
        return spec


class SpecAugment(nn.Module):
    """Combined SpecAugment: time + frequency masking.

    Args:
        time_mask_ratio: Max fraction of time steps masked.
        freq_mask_ratio: Max fraction of frequency bins masked.
        num_time_masks: Number of time masks.
        num_freq_masks: Number of frequency masks.
    """

    def __init__(
        self,
        time_mask_ratio: float = 0.2,
        freq_mask_ratio: float = 0.2,
        num_time_masks: int = 2,
        num_freq_masks: int = 2,
    ):
        super().__init__()
        self.time_mask = TimeMasking(time_mask_ratio, num_time_masks)
        self.freq_mask = FrequencyMasking(freq_mask_ratio, num_freq_masks)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        spec = self.time_mask(spec)
        spec = self.freq_mask(spec)
        return spec


class RandomTimeShift(nn.Module):
    """Randomly shift the spectrogram in time (circular shift).

    Args:
        max_shift_ratio: Maximum fraction of time steps to shift.
    """

    def __init__(self, max_shift_ratio: float = 0.3):
        super().__init__()
        self.max_shift_ratio = max_shift_ratio

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        _, _, time_steps = spec.shape
        max_shift = int(time_steps * self.max_shift_ratio)
        shift = torch.randint(-max_shift, max_shift + 1, (1,)).item()
        return torch.roll(spec, shifts=shift, dims=-1)
