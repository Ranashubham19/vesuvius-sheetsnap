"""Linux process benchmark for #2923. Includes mesh read, bridge, write and reread."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from sheetsnap.repair import recurring_stripes, find_fillable_holes
from sheetsnap.tifxyz_io import read_tifxyz, write_tifxyz
from sheetsnap.tiled import inpaint_holes_tiled


def run(source, output):
    start = time.perf_counter()
    mesh = read_tifxyz(source)
    mask, starts = recurring_stripes(mesh.valid, 8)
    general = find_fillable_holes(mesh.valid, 12)
    assert mesh.shape == (2376, 9268)
    assert not np.any(mask & ~general)
    print(f"starts={starts}, count={mask.sum()}, general={general.sum()}", flush=True)
    assert len(starts) == 43 and mask.sum() == 715536
    detected = time.perf_counter()
    result = inpaint_holes_tiled(mesh, None, fill_mask=mask)
    solved = time.perf_counter()
    write_tifxyz(result.mesh, output)
    reread = read_tifxyz(output)
    assert np.array_equal(reread.valid, mesh.valid | mask)
    for axis in "xyz":
        a = getattr(mesh, axis).view(np.uint32)
        b = getattr(reread, axis).view(np.uint32)
        assert np.all((a == b) | ~mesh.valid)
    print(json.dumps(dict(shape=mesh.shape, known=int(mesh.valid.sum()), filled=int(mask.sum()),
                          additional_general_targets=int(general.sum() - mask.sum()),
                          known_coordinates_bit_identical=True, ct_sampled=False,
                          load_and_detect_s=detected-start, bridge_s=solved-detected,
                          total_s=time.perf_counter()-start,
                          peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    run(args.source, args.output)
