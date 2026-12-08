"""JSON writing that never emits NaN/Infinity (browsers' JSON.parse rejects them)."""
from __future__ import annotations

import json
import math
from pathlib import Path


def clean(o):
    """Recursively replace NaN/±Infinity (Python or numpy floats) with None."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    try:                                    # numpy scalars
        import numpy as np
        if isinstance(o, np.generic):
            return clean(o.item())
    except ImportError:                     # pragma: no cover
        pass
    return o


def dumps(o, **kw) -> str:
    kw.setdefault("ensure_ascii", False)
    return json.dumps(clean(o), allow_nan=False, default=str, **kw)


def write(path: Path, o, **kw):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(dumps(o, **kw))
