import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

def pytest_addoption(parser):
    parser.addoption(
        "--checkpoint",
        action="store",
        default=None,
        help="Path to the model checkpoint (.pt file)"
    )

@pytest.fixture
def checkpoint_path(request):
    """Obtain the checkpoint path from the command line. If not provided, skip the test."""
    path = request.config.getoption("--checkpoint")
    if path is None:
        pytest.skip("Please specify the checkpoint path through --checkpoint")
    return path