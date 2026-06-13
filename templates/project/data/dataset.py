"""Standard Dataset implementation template.

Pattern:
- Accept paths + labels in __init__
- Accept transform callable (torchvision.transforms or albumentations)
- __getitem__ only does: load -> apply transform -> return
- Complex logic belongs in transforms, not in __getitem__
"""

from torch.utils.data import Dataset
from typing import Tuple, Optional, Callable, List
from pathlib import Path
from PIL import Image
import torch


class ImageDataset(Dataset):
    """Generic image dataset loading from file paths.

    Args:
        image_paths: List of image file paths.
        labels: List of integer class labels.
        transform: Callable transform to apply to images (e.g., torchvision.transforms.Compose).

    Example:
        >>> dataset = ImageDataset(
        ...     image_paths=["data/img_001.jpg", "data/img_002.jpg"],
        ...     labels=[0, 1],
        ...     transform=train_transforms,
        ... )
        >>> image, label = dataset[0]
        >>> print(image.shape)  # torch.Size([3, 224, 224])
    """

    def __init__(
        self,
        image_paths: List[Path],
        labels: List[int],
        transform: Optional[Callable] = None,
    ):
        assert len(image_paths) == len(labels), (
            f"Mismatched lengths: {len(image_paths)} images vs {len(labels)} labels"
        )
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Load image, apply transforms, return (image, label)."""
        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def build_transforms(
    image_size: int = 224,
    mean: List[float] = None,
    std: List[float] = None,
    augment: bool = True,
) -> Tuple[Callable, Callable]:
    """Build train and validation transforms.

    Args:
        image_size: Target image size (square).
        mean: Normalization mean (ImageNet default if None).
        std: Normalization std (ImageNet default if None).
        augment: Include data augmentation in train transforms.

    Returns:
        (train_transform, val_transform) tuple.
    """
    from torchvision.transforms import v2

    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]

    # Validation: only resize + normalize
    val_transform = v2.Compose([
        v2.Resize((image_size, image_size)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean, std=std),
    ])

    if not augment:
        return val_transform, val_transform

    # Training: resize + augment + normalize
    train_transform = v2.Compose([
        v2.Resize((image_size, image_size)),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomRotation(degrees=10),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean, std=std),
    ])

    return train_transform, val_transform
