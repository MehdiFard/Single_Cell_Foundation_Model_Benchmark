"""Read optional run-local settings while preserving the standalone defaults."""

from decimal import Decimal, ROUND_CEILING
from functools import cache
import json
import os
from pathlib import Path


@cache
def settings():
    path = os.environ.get("SCFM_PROTOCOL")
    return json.loads(Path(path).read_text()) if path else {}


def setting(name, default):
    return settings().get(name, default)


def minimum_detection(n_train, fraction=None):
    fraction = Decimal(str(setting("detection_fraction", 0.01) if fraction is None else fraction))
    return int((n_train * fraction).to_integral_value(rounding=ROUND_CEILING))
