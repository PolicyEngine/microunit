"""Compare the packaged snapshots with an independent regeneration."""

import subprocess
import sys
from difflib import unified_diff
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/microunit/data"


def test_generated_parameters(tmp_path):
    try:
        version("policyengine-us")
    except PackageNotFoundError:
        pytest.skip("Install microunit[parameters] for the policyengine-us drift check")

    subprocess.run(
        [
            sys.executable,
            ROOT / "tools/generate_parameters.py",
            "--output-dir",
            tmp_path,
        ],
        check=True,
    )
    for name in (
        "dependent_age_limits",
        "dependent_gross_income_limit",
        "substantial_gainful_activity",
    ):
        committed = DATA / f"{name}.yaml"
        generated = tmp_path / committed.name
        if committed.read_bytes() != generated.read_bytes():
            pytest.fail(
                "".join(
                    unified_diff(
                        committed.read_bytes().decode().splitlines(True),
                        generated.read_bytes().decode().splitlines(True),
                        fromfile=str(committed),
                        tofile=str(generated),
                    )
                )
            )
