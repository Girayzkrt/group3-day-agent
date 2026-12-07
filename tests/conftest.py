import json
import sys
from pathlib import Path

import pytest

# Run the tests from the source tree, without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Copies of the 5 gold days from cltl/ma-communicative-robots (branch 2026), data/example_days
EXAMPLE_DAYS = sorted((Path(__file__).parent / "fixtures" / "example_days").glob("day*.json"))


@pytest.fixture(params=EXAMPLE_DAYS, ids=lambda path: path.stem)
def example_day(request):
    return json.loads(request.param.read_text(encoding="utf-8"))
