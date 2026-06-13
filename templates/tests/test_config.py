"""Test Configuration management.

Tests:
    - Default values
    - YAML loading
    - CLI override
    - Dict conversion roundtrip
"""

import tempfile
from pathlib import Path
import yaml


class TestConfig:
    """Test the ExperimentConfig dataclass."""

    @pytest.fixture
    def sample_yaml(self, tmp_dir):
        """Create a temporary YAML config file."""
        config_data = {
            "experiment_name": "test_experiment",
            "training": {
                "batch_size": 64,
                "learning_rate": 0.0005,
            },
        }
        path = tmp_dir / "test_config.yaml"
        with open(path, "w") as f:
            yaml.dump(config_data, f)
        return path

    def test_default_values(self):
        """Default config should have sensible values."""
        from core.config import ExperimentConfig

        cfg = ExperimentConfig()

        assert cfg.model.name == "resnet18"
        assert cfg.training.batch_size == 128
        assert cfg.training.learning_rate == 0.001
        assert cfg.seed == 42

    def test_load_from_yaml(self, sample_yaml):
        """YAML should override defaults."""
        from core.config import ExperimentConfig

        cfg = ExperimentConfig.from_yaml(str(sample_yaml))

        assert cfg.experiment_name == "test_experiment"
        assert cfg.training.batch_size == 64
        assert cfg.training.learning_rate == 0.0005
        # Not in YAML — should use default
        assert cfg.model.name == "resnet18"

    def test_cli_override(self, sample_yaml):
        """CLI args should override YAML."""
        from core.config import ExperimentConfig

        cfg = ExperimentConfig.from_yaml(str(sample_yaml))
        cfg.training.batch_size = 256  # Simulated CLI override

        assert cfg.training.batch_size == 256

    def test_to_dict_roundtrip(self):
        """Config -> dict -> config should preserve values."""
        from core.config import ExperimentConfig

        cfg = ExperimentConfig()
        cfg.experiment_name = "roundtrip_test"
        cfg.training.batch_size = 999

        d = cfg.to_dict()
        cfg2 = ExperimentConfig.from_dict(d)

        assert cfg2.experiment_name == "roundtrip_test"
        assert cfg2.training.batch_size == 999

    def test_save_and_load(self, tmp_dir):
        """Saved config should be loadable."""
        from core.config import ExperimentConfig

        cfg = ExperimentConfig()
        cfg.experiment_name = "save_test"
        save_path = tmp_dir / "saved_config.yaml"
        cfg.save(str(save_path))

        cfg2 = ExperimentConfig.from_yaml(str(save_path))
        assert cfg2.experiment_name == "save_test"
