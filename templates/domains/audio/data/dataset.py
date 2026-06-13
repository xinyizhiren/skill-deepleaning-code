"""Audio Dataset — waveform loading + mel spectrogram conversion.

Pattern:
    - Load audio files (wav, mp3, flac) via torchaudio
    - Convert to mel spectrogram (or keep as raw waveform)
    - Return (spectrogram, label) for classification tasks

Supports both classification and pretrained model (Wav2Vec2, HuBERT) modes.
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Optional, Callable, Union, Tuple
import logging

logger = logging.getLogger(__name__)


class AudioClassificationDataset(Dataset):
    """Audio classification dataset.

    Args:
        audio_paths: List of audio file paths.
        labels: List of integer class labels.
        sample_rate: Target sample rate (resampled if needed).
        duration: Target duration in seconds (pad/truncate).
        n_mels: Number of mel filterbanks.
        n_fft: FFT window size.
        hop_length: Hop length for spectrogram.
        transform: Optional spectrogram augmentation (SpecAugment).

    Example:
        >>> dataset = AudioClassificationDataset(
        ...     audio_paths=["audio/cat.wav", "audio/dog.wav"],
        ...     labels=[0, 1],
        ...     sample_rate=16000,
        ...     duration=3.0,
        ... )
        >>> spec, label = dataset[0]
        >>> spec.shape  # torch.Size([1, n_mels, time_frames])
    """

    def __init__(
        self,
        audio_paths: List[Path],
        labels: List[int],
        sample_rate: int = 16000,
        duration: float = 3.0,
        n_mels: int = 64,
        n_fft: int = 1024,
        hop_length: int = 512,
        transform: Optional[Callable] = None,
    ):
        assert len(audio_paths) == len(labels)
        self.audio_paths = audio_paths
        self.labels = labels
        self.sample_rate = sample_rate
        self.duration = duration
        self.num_samples = int(sample_rate * duration)
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.transform = transform

        # Build mel spectrogram transform
        try:
            import torchaudio
            self.mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
            )
            self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()
        except ImportError:
            logger.warning("torchaudio not available. Install with: pip install torchaudio")

    def __len__(self) -> int:
        return len(self.audio_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        import torchaudio

        # Load audio
        waveform, sr = torchaudio.load(self.audio_paths[idx])

        # Resample if needed
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        # Mix down to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Pad or truncate to target duration
        if waveform.shape[1] < self.num_samples:
            waveform = torch.nn.functional.pad(
                waveform, (0, self.num_samples - waveform.shape[1])
            )
        else:
            waveform = waveform[:, :self.num_samples]

        # Convert to mel spectrogram
        mel_spec = self.mel_transform(waveform)
        mel_spec = self.amplitude_to_db(mel_spec)

        # Apply augmentation
        if self.transform:
            mel_spec = self.transform(mel_spec)

        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return mel_spec, label


class AudioPretrainedDataset(Dataset):
    """Dataset for pretrained audio models (Wav2Vec2, HuBERT, etc.).

    Returns raw waveforms and labels, letting the model's feature extractor
    handle the conversion.

    Args:
        audio_paths: List of audio file paths.
        labels: List of integer labels.
        sample_rate: Target sample rate (usually 16000 for Wav2Vec2).
        duration: Target duration in seconds.
    """

    def __init__(
        self,
        audio_paths: List[Path],
        labels: List[int],
        sample_rate: int = 16000,
        duration: float = 10.0,
    ):
        assert len(audio_paths) == len(labels)
        self.audio_paths = audio_paths
        self.labels = labels
        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * duration)

    def __len__(self) -> int:
        return len(self.audio_paths)

    def __getitem__(self, idx: int) -> dict:
        import torchaudio

        waveform, sr = torchaudio.load(self.audio_paths[idx])

        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Pad or truncate
        if waveform.shape[1] < self.num_samples:
            waveform = torch.nn.functional.pad(
                waveform, (0, self.num_samples - waveform.shape[1])
            )
        else:
            waveform = waveform[:, :self.num_samples]

        return {
            "input_values": waveform.squeeze(0),  # (T,)
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }
