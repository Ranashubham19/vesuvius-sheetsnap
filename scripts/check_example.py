"""Replay the issue's local inpaint command against live CT after the benchmarks."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import numpy as np

from run_all_benchmarks import CACHE, DOC, INPUTS, OUT
from sheetsnap.tifxyz_io import read_tifxyz


def main():
    text = (DOC / "issue-2923.md").read_text(encoding='utf-8')
    start = text.index("sheetsnap inpaint --mesh")
    command = text[start:text.index(chr(96)*3, start)].replace("\\\n", " ")
    args = shlex.split(command)
    assert args[:4] == ["sheetsnap", "inpaint", "--mesh", "paris4"]
    assert args[args.index("--volume")+1] == INPUTS["bucket"] + "/" + INPUTS["volumes"]["paris4"]
    args[3] = str((CACHE / "meshes/paris4").resolve())
    latest = OUT / (OUT / "latest.txt").read_text(encoding='utf-8').strip()
    expected = read_tifxyz(latest / "exp7.tifxyz")
    before = read_tifxyz(args[3]).crop(1176, 1200, 6398, 6422)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "sheetsnap.cli", *args[1:]], cwd=tmp, check=True)
        after = read_tifxyz(Path(tmp) / "repaired.tifxyz")
        markers = json.loads((Path(tmp) / "stripe.vc3d.json").read_text(encoding='utf-8'))
        points = markers["collections"]["1"]["points"]
        assert len(points) == (~before.valid).sum() == 192
        assert np.array_equal([points[str(i+1)]["p"] for i in range(192)], after.xyz[~before.valid])
        assert np.array_equal(before.xyz[before.valid], after.xyz[before.valid])
        assert after.valid.all() and np.array_equal(after.valid, expected.valid)
        assert np.array_equal(after.xyz.view("u4"), expected.xyz.view("u4"))
    print("Issue command matched Experiment 7 exactly, including all 192 marker coordinates")


if __name__ == "__main__":
    main()
