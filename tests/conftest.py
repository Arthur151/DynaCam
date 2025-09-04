"""
Shared pytest fixtures for DynaCam evaluation and visualization tests.
"""

import os
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any

import pytest
import numpy as np


@pytest.fixture
def temp_dir():
    """Create a temporary directory that gets cleaned up after test."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_data_dir(temp_dir):
    """Create a sample data directory structure for testing."""
    data_dir = Path(temp_dir) / "test_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample subdirectories
    (data_dir / "annotations").mkdir()
    (data_dir / "video_frames").mkdir()
    (data_dir / "predictions").mkdir()
    
    yield str(data_dir)


@pytest.fixture
def sample_annotations():
    """Create sample annotation data for testing."""
    return {
        'frame_ids': np.array([0, 1, 2, 3, 4]),
        'world_grots': np.random.randn(1, 5, 3),
        'world_trans': np.random.randn(1, 5, 3),
        'kp2ds': np.random.randn(1, 5, 24, 3),
        'kp3ds': np.random.randn(1, 5, 24, 3),
        'poses': np.random.randn(1, 5, 24, 3, 3),
        'betas': np.random.randn(1, 10),
        'camera_intrinsics': np.eye(3),
        'camera_extrinsics': np.eye(4)
    }


@pytest.fixture
def sample_trajectory():
    """Create sample trajectory data for testing."""
    timestamps = np.linspace(0, 1, 10)
    positions = np.random.randn(10, 3)
    orientations = np.random.randn(10, 4)  # quaternions
    trajectory = np.concatenate([positions, orientations], axis=1)
    return trajectory, timestamps


@pytest.fixture
def mock_config():
    """Create mock configuration for testing."""
    return {
        'root_dir': '/tmp/test_data',
        'prediction_dir': '/tmp/test_predictions',
        'coverage_threshold': 80,
        'test_timeout': 30,
        'visualization': {
            'width': 640,
            'height': 480,
            'fps': 30
        },
        'evaluation': {
            'missing_punish': [2, 4],
            'joint_num': 24,
            'align_trajectories': True
        }
    }


@pytest.fixture
def sample_image_paths(temp_dir):
    """Create sample image file paths for testing."""
    image_dir = Path(temp_dir) / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    
    image_paths = []
    for i in range(5):
        image_path = image_dir / f"frame_{i:06d}.jpg"
        # Create empty files for testing
        image_path.touch()
        image_paths.append(str(image_path))
    
    return image_paths


@pytest.fixture
def mock_sequence_data():
    """Create mock sequence data for testing."""
    return {
        'seq_001': {
            'frame_ids': np.array([0, 1, 2, 3]),
            'world_grots': np.random.randn(1, 4, 3),
            'world_trans': np.random.randn(1, 4, 3),
        },
        'seq_002': {
            'frame_ids': np.array([0, 1, 2, 3, 4]),
            'world_grots': np.random.randn(1, 5, 3),
            'world_trans': np.random.randn(1, 5, 3),
        }
    }


@pytest.fixture
def prediction_results():
    """Create mock prediction results for testing."""
    return {
        'seq_001': (
            {0: 0, 1: 1, 2: 2, 3: 3},  # frame2ind
            np.random.randn(4, 24, 3),   # kp_2d_pred
            np.random.randn(4, 3),       # root_trans_world
            np.random.randn(4, 3)        # root_rot_world
        ),
        'seq_002': None  # Missing prediction case
    }


def pytest_configure(config):
    """Configure pytest session."""
    # Set numpy print options for consistent test output
    np.set_printoptions(precision=3, suppress=True)


# Marker fixtures for test categorization
@pytest.fixture(autouse=True)
def setup_test_environment(monkeypatch):
    """Set up test environment variables."""
    monkeypatch.setenv("PYTEST_RUNNING", "true")
    monkeypatch.setenv("NUMEXPR_MAX_THREADS", "1")  # Limit threads for tests


@pytest.fixture
def numpy_random_seed():
    """Set numpy random seed for reproducible tests."""
    np.random.seed(42)
    yield
    # Reset to random state after test
    np.random.seed(None)