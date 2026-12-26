"""Load exactly the reviewed NumPy implementation from ScrollPrize/villa PR 3120."""

import hashlib
from types import ModuleType
from pathlib import Path
import sys

COMMIT = "beae556abbed2cfef86d4954eeef830610ce3239"
DIGEST = "41817f2f5259e182c6f46f77b0f67aab78e0deab9ffac417aeae89d0e24f1e15"


def load_pr(filename):
    source = Path(filename).read_bytes()
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Expected unchanged stripe_repair.py from PR 3120 at " + COMMIT)
    module = ModuleType("villa_stripe_repair")
    sys.modules[module.__name__] = module
    exec(compile(source, str(filename), "exec"), module.__dict__)
    return module
