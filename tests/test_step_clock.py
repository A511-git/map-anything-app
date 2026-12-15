"""Stage timings print the step and the running total."""

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "custom_scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from helper import StepClock


def test_lap_prints_step_and_total(capsys):
    clock = StepClock()
    clock.lap("read jobdata")
    line = capsys.readouterr().out.strip()
    assert line.startswith("[+")
    assert "total" in line
    assert line.endswith("read jobdata")
