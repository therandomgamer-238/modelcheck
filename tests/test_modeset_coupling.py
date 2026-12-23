"""Native two-delivery Craig-Bampton coupling."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from modeset.cli import main
from modeset.couple import (
    assemble_craig_bampton,
    check_coupled_deliveries,
    couple_deliveries,
    expand_coupled_bset,
    recover_coupled_force,
)
from modeset.delivery import read_delivery

ROOT = Path(__file__).resolve().parents[1]
PLATE1 = ROOT / "data" / "craig_bampton_deliveries" / "plate1_cb"
PLATE2 = ROOT / "data" / "craig_bampton_deliveries" / "plate2_cb"
OUTBOARD = ROOT / "data" / "craig_bampton_deliveries" / "pyyeti_outboard"


def test_two_plate_deliveries_share_the_interface_bset():
    left = read_delivery(PLATE1)
    right = read_delivery(PLATE2)
    assert left.n_bset == 34
    assert right.n_bset == 34
    coupled = assemble_craig_bampton(left, right)
    assert coupled.ndof == left.n_qset + right.n_qset + 34
    assert coupled.bset_map.tolist() == list(range(34))


def test_coupled_reduction_recovers_physical_bset_and_interface_force():
    left = read_delivery(PLATE1)
    right = read_delivery(PLATE2)
    report = check_coupled_deliveries(left, right, 13)
    assert report["passed"]
    assert report["reduced_dof"] < report["craig_bampton_dof"]
    assert report["max_frequency_error"] < 0.01
    assert report["bset_displacement_relative_error"] < 0.05
    assert report["left_force_relative_error"] < 0.10
    assert report["right_force_relative_error"] < 0.10
    coupled = couple_deliveries(left, right, 13)
    q_red = np.zeros(coupled.ndof)
    q_red[-1] = 1.0
    bset = expand_coupled_bset(coupled, q_red)
    assert bset.shape == (34,)
    assert np.linalg.norm(bset) > 0.0
    force = recover_coupled_force(coupled, q_red, np.zeros_like(q_red), side="left")
    assert force.shape == (34,)


def test_mismatched_bset_cannot_couple():
    left = read_delivery(PLATE1)
    other = read_delivery(OUTBOARD)
    try:
        assemble_craig_bampton(left, other)
    except ValueError as exc:
        assert "B-set" in str(exc)
    else:
        raise AssertionError("mismatched deliveries should not couple")


def test_cli_couple_and_check_couple(tmp_path):
    out = tmp_path / "coupled"
    status = main(["couple", str(PLATE1), str(PLATE2), "--modes", "13", "--out", str(out)])
    assert status == 0
    assert (out / "coupled.op4").exists()
    assert (out / "identity.json").exists()
    report = tmp_path / "couple_check.json"
    status = main(["check-couple", str(PLATE1), str(PLATE2), "--modes", "13", "--out", str(report)])
    assert status == 0
    assert report.exists()
