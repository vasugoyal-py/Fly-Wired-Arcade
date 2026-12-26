import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def test_showdown_renderer_headless_smoke(tmp_path):
    output = tmp_path / "smoke.gif"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "record_showdown.py"),
            "--frames",
            "3",
            "--fps",
            "15",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    with Image.open(output) as gif:
        assert gif.format == "GIF"
        assert gif.n_frames == 3
        assert gif.size == (1200, 700)
