import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support_agent.cases import build_dataset  # noqa: E402


@pytest.fixture(scope="session")
def dataset():
    return build_dataset(n_per_category=6, seed=7)
