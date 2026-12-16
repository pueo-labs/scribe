"""Check an installed Scribe distribution for patched dependency floors.

`uv tool install` does not use uv.lock. The wheel metadata is the contract that
fresh installs resolve.
"""

from __future__ import annotations

import importlib.metadata
import re
import sys

SECURITY_FLOORS = {
    "pillow": ">=13.0.0",
    "filelock": ">=4.5.0",
    "setuptools": ">=84.1.0",
}
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


def requirement_name(requirement: str) -> str:
    bare = requirement.split(";", 1)[0].strip()
    match = _NAME.match(bare)
    if match is None:
        raise ValueError(f"Malformed requirement: {requirement!r}")
    return re.sub(r"[-_.]+", "-", match.group(0)).lower()


def _numeric_version(text: str) -> tuple[int, ...]:
    numbers: list[int] = []
    for part in text.split("."):
        digits = ""
        for char in part:
            if char.isdigit():
                digits += char
            else:
                break
        if not digits:
            break
        numbers.append(int(digits))
    return tuple(numbers)


def _version_at_least(declared: tuple[int, ...], required: tuple[int, ...]) -> bool:
    width = max(len(declared), len(required))
    padded_declared = declared + (0,) * (width - len(declared))
    padded_required = required + (0,) * (width - len(required))
    return padded_declared >= padded_required


def requirement_meets_floor(spec: str, floor: str) -> bool:
    """Return True when ``spec`` excludes every version older than ``floor``.

    ``floor`` is a minimum such as ``>=4.5.0``. A higher lower bound such as
    ``filelock>=4.5.3`` still meets that advisory floor.
    """
    if not floor.startswith(">="):
        raise ValueError(f"Unsupported security floor: {floor}")
    required = _numeric_version(floor[2:])
    if ">=" not in spec or not required:
        return False
    declared = _numeric_version(spec.split(">=", 1)[1].split(",", 1)[0].strip())
    if not declared:
        return False
    return _version_at_least(declared, required)


def floor_failures(requirements: list[str]) -> list[str]:
    found: dict[str, list[str]] = {name: [] for name in SECURITY_FLOORS}
    for requirement in requirements:
        name = requirement_name(requirement)
        if name not in found:
            continue
        found[name].append(requirement.split(";", 1)[0].replace(" ", ""))
    failures = [f"missing {name}" for name, specs in found.items() if not specs]
    failures.extend(
        f"{spec} is below {SECURITY_FLOORS[name]}"
        for name, specs in found.items()
        for spec in specs
        if not requirement_meets_floor(spec, SECURITY_FLOORS[name])
    )
    return failures


def main() -> int:
    requirements = list(importlib.metadata.requires("scribe") or [])
    failures = floor_failures(requirements)
    if failures:
        print("Installed Scribe metadata failed security floors:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1
    print("Installed Scribe metadata meets the security floors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
