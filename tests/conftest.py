import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIRMWARE_ELF = REPO / "build" / "firmware.elf"


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: 需要 Renode 的端到端用例")


@pytest.fixture(scope="session")
def repo() -> Path:
    return REPO
