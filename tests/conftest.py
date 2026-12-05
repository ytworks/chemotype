import pytest

from chemotype.chem import Chemistry


@pytest.fixture(scope="session")
def chemistry():
    return Chemistry()
