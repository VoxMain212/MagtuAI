"""Shared on-disk input and validation for benchmark experiments."""

from hashlib import sha256
import json
import math
from pathlib import Path

from ..contracts import Contracts


def contracts():
    return Contracts(Path(__file__).resolve().parents[3] / "contracts")


def digest(raw):
    return sha256(raw).hexdigest()


def reject_constant(token):
    raise ValueError(f"Nonfinite JSON: {token}")


def finite_float(token):
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON number")
    return number


def parse(raw):
    return json.loads(raw, parse_constant=reject_constant, parse_float=finite_float)


def jsonl(raw):
    return [parse(line) for line in raw.decode("utf-8").split("\n") if line.strip()]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def record(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def require(validator, value, label):
    error = next(validator.iter_errors(value), None)
    if error is not None:
        location = ".".join(map(str, error.absolute_path)) or "<root>"
        raise ValueError(f"{label}: invalid field {location} ({error.validator})")
