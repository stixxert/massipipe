"""The synthetic corpus must be reproducible from its seed, not from run order."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATOR = ROOT / "scripts" / "make_synthetic_dataset.py"


def digest_tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def make(out: Path, *, skip: bool = False) -> dict[str, str]:
    command = [
        sys.executable, str(GENERATOR), "--out", str(out), "--images", "2",
        "--lines", "3", "--samples", "8", "--bands", "4", "--seed", "7",
        "--stamp", "20260101",
    ]
    if skip:
        command.append("--skip-existing")
    subprocess.run(command, check=True, cwd=ROOT, capture_output=True, text=True)
    return digest_tree(out)


def test_same_seed_same_bytes(tmp_path: Path) -> None:
    first = make(tmp_path / "a")
    second = make(tmp_path / "b")
    assert first == second


def test_skip_existing_does_not_change_anything(tmp_path: Path) -> None:
    before = make(tmp_path / "one")
    after = make(tmp_path / "one", skip=True)
    assert before == after


def test_delivered_contract(tmp_path: Path) -> None:
    """The fixture must carry the sensor's file structure, not just its names."""
    root = tmp_path / "contract"
    make(root)
    icp = next((root / "calibration").glob("*.icp"))
    with __import__("zipfile").ZipFile(icp) as archive:
        names = archive.namelist()
    assert len(names) == 504
    assert len([name for name in names if name.startswith("offset_")
                and name.endswith(".bip")]) == 250
    assert "gain.bip.hdr" in names and "offset.bip.hdr" in names
    lcf = next((root / "0_raw").glob("*/*.lcf"))
    assert len(lcf.read_text().splitlines()[0].split()) == 11
    spec = next((root / "0_raw").glob("*/*.spec"))
    assert spec.stat().st_size == 2048 * 8
