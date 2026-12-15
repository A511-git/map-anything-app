"""The panorama pipeline writes into the output folder it is given."""

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "custom_scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from calibrate_equirect_pano import scene_output_dir


def test_output_folder_is_used_as_given():
    output = Path("/output")
    scene = scene_output_dir(output, Path("/input/test"))
    assert scene == output
    assert scene.name != "test"
