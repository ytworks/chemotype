import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from chemotype.chem import Chemistry


@pytest.fixture(scope="session")
def chemistry():
    return Chemistry()
