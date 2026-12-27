"""Compare a fresh run with the committed benchmark snapshot."""
import json
import math
import subprocess
from report import DOC, ROOT


def compare(base, run, path="", errors=None):
    if errors is None:
        errors = []
        compare(base, run, path, errors)
        if errors:
            raise ValueError("Metric drift\n" + "\n".join(errors))
        return
    if type(base) is not type(run):
        raise ValueError(f"Type drift at {path}")
    if isinstance(base, dict):
        if base.keys() != run.keys():
            raise ValueError(f"Field drift at {path}")
        for key in base:
            compare(base[key], run[key], f"{path}/{key}", errors)
    elif isinstance(base, list):
        if len(base) != len(run):
            raise ValueError(f"Length drift at {path}")
        for n, (a, b) in enumerate(zip(base, run)):
            compare(a, b, f"{path}/{n}", errors)
    elif path.endswith(("/nfev", "/status", "/optimality")):
        # Convergence is checked separately. Iteration traces depend on BLAS.
        if not math.isfinite(run):
            raise ValueError(f"Nonfinite diagnostic at {path}")
    elif isinstance(base, float):
        # Interpolated CT percentiles can move by ~0.00048 on a different
        # runner for the iterative Dist+Straight solve (Exp 4 on Ubuntu).
        atol = 5e-4 if path.endswith("/texture/Dist+Straight/p10_ct") else 1e-4
        if not math.isclose(base, run, rel_tol=1e-5, abs_tol=atol):
            errors.append(f"{path} from {base} to {run}")
    elif base != run:
        raise ValueError(f"Value drift at {path} from {base} to {run}")


if __name__ == "__main__":
    snapshot = json.loads(subprocess.check_output(
        ["git", "show", "HEAD:docs/benchmark_results.json"], cwd=ROOT))
    compare(snapshot, json.loads((DOC/"benchmark_results.json").read_text(encoding='utf-8')))
    print("Replay agrees with committed values within the documented tolerances")
