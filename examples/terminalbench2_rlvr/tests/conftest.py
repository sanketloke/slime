from __future__ import annotations

import sys
from pathlib import Path

import pytest


SLIME_ROOT = Path(__file__).resolve().parents[3]
if str(SLIME_ROOT) not in sys.path:
    sys.path.insert(0, str(SLIME_ROOT))


@pytest.fixture
def anyio_backend():
    return "asyncio"
