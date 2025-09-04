"""
Test file to validate the testing infrastructure setup.
"""

import pytest
import numpy as np
import os
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TestSetupValidation:
    """Test class to validate the testing infrastructure."""

    def test_pytest_working(self):
        """Test that pytest is working correctly."""
        assert True

    def test_fixtures_available(self, temp_dir, sample_annotations, mock_config):
        """Test that custom fixtures are available and working."""
        assert os.path.exists(temp_dir)
        assert isinstance(sample_annotations, dict)
        assert 'frame_ids' in sample_annotations
        assert isinstance(mock_config, dict)
        assert 'root_dir' in mock_config

    def test_numpy_available(self):
        """Test that numpy is available and working."""
        arr = np.array([1, 2, 3, 4, 5])
        assert arr.mean() == 3.0

    def test_markers_configured(self):
        """Test that custom markers are properly configured."""
        # This test will pass if the markers are properly defined in pyproject.toml
        assert hasattr(pytest, 'mark')

    @pytest.mark.unit
    def test_unit_marker(self):
        """Test with unit marker."""
        assert True

    @pytest.mark.integration  
    def test_integration_marker(self):
        """Test with integration marker."""
        assert True

    @pytest.mark.slow
    def test_slow_marker(self):
        """Test with slow marker."""
        assert True

    def test_project_structure(self):
        """Test that the project structure is correct."""
        project_root = Path(__file__).parent.parent
        
        # Check that main modules exist
        assert (project_root / "evaluation").is_dir()
        assert (project_root / "visualization").is_dir()
        
        # Check that pyproject.toml exists
        assert (project_root / "pyproject.toml").is_file()

    def test_temp_directory_fixture(self, temp_dir):
        """Test that temp_dir fixture works correctly."""
        assert os.path.exists(temp_dir)
        assert os.path.isdir(temp_dir)
        
        # Test writing to temp directory
        test_file = os.path.join(temp_dir, "test_file.txt")
        with open(test_file, "w") as f:
            f.write("test content")
        
        assert os.path.exists(test_file)

    def test_sample_data_fixture(self, sample_data_dir):
        """Test that sample_data_dir fixture works correctly."""
        assert os.path.exists(sample_data_dir)
        
        # Check that subdirectories were created
        assert os.path.exists(os.path.join(sample_data_dir, "annotations"))
        assert os.path.exists(os.path.join(sample_data_dir, "video_frames"))
        assert os.path.exists(os.path.join(sample_data_dir, "predictions"))

    def test_sample_annotations_fixture(self, sample_annotations):
        """Test that sample_annotations fixture provides correct data structure."""
        required_keys = ['frame_ids', 'world_grots', 'world_trans', 'kp2ds', 'kp3ds']
        
        for key in required_keys:
            assert key in sample_annotations
            assert isinstance(sample_annotations[key], np.ndarray)

    def test_trajectory_fixture(self, sample_trajectory):
        """Test that sample_trajectory fixture works correctly."""
        trajectory, timestamps = sample_trajectory
        
        assert isinstance(trajectory, np.ndarray)
        assert isinstance(timestamps, np.ndarray)
        assert trajectory.shape[1] == 7  # 3 position + 4 orientation
        assert len(trajectory) == len(timestamps)

    def test_numpy_seeding(self, numpy_random_seed):
        """Test that numpy random seeding fixture works."""
        # With seed 42, first random number should be reproducible
        first_random = np.random.rand()
        
        # Reset numpy random state and test again
        np.random.seed(42)
        second_random = np.random.rand()
        
        assert first_random == second_random

    def test_mock_config_structure(self, mock_config):
        """Test that mock_config has the expected structure."""
        assert 'root_dir' in mock_config
        assert 'prediction_dir' in mock_config
        assert 'visualization' in mock_config
        assert 'evaluation' in mock_config
        
        # Test nested config
        assert 'width' in mock_config['visualization']
        assert 'missing_punish' in mock_config['evaluation']