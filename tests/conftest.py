from __future__ import annotations

from pathlib import Path

import pytest

from sitetruth.records import ProjectRecords

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_project"


@pytest.fixture(scope="session")
def records() -> ProjectRecords:
    return ProjectRecords.load(SAMPLE)
