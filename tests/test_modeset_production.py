"""Production solve, expand, recover, and optional Craig-Bampton checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from modeset.cli import main
from modeset.couple import (
    assemble_craig_bampton,
    couple_deliveries,
    expand_coupled_sides,
    project_physical_coupled_load,
    recover_coupled_sides,
)
from modeset.delivery import read_delivery
from modeset.recover import recover_force
from modeset.solve import (
    expand_solution,
    harmonic_response,
    read_coupled_model,
    recover_expanded,
    solve_coupled_model,
)

ROOT = Path(__file__).resolve().parents[1]
PLATE1 = ROOT / "data" / "craig_bampton_deliveries" / "plate1_cb"
PLATE2 = ROOT / "data" / "craig_bampton_deliveries" / "plate2_cb"
OUTBOARD = ROOT / "data" / "craig_bampton_deliveries" / "pyyeti_outboard"
FREQ_HZ = 400.0
LOSS = 0.02


def _relative(reference: np.ndarray, value: np.ndarray) -> float:
    denom = float(np.linalg.norm(reference))
    if denom == 0.0:
        return float(np.linalg.norm(value))
    return float(np.linalg.norm(value - reference) / denom)


def test_coupled_solve_expand_recover_physical_interface_quantities():
    left = read_delivery(PLATE1)
    right = read_delivery(PLATE2)
    coupled = couple_deliveries(left, right, 13)
    tip = next(point for point in right.load_points if point.name == "tip")
    solved = solve_coupled_model(coupled, tip, side="right", freq_hz=FREQ_HZ, loss=LOSS)
    recovered = recover_coupled_sides(coupled, solved.q_red, solved.q_red_ddot)
    expanded = expand_coupled_sides(coupled, solved.q_red)

    physical = assemble_craig_bampton(left, right)
    force_cb = project_physical_coupled_load(physical, tip, side="right")
    q_cb, q_cb_ddot = harmonic_response(physical.mass, physical.stiffness, force_cb, FREQ_HZ, LOSS)
    bset_cb = q_cb[physical.bset_slice]
    left_state = np.zeros(left.ndof, dtype=complex)
    left_state[left.qset_indices] = q_cb[: physical.n_qset_left]
    left_state[left.bset_indices] = bset_cb
    left_ddot = np.zeros(left.ndof, dtype=complex)
    left_ddot[left.qset_indices] = q_cb_ddot[: physical.n_qset_left]
    left_ddot[left.bset_indices] = q_cb_ddot[physical.bset_slice]
    right_state = np.zeros(right.ndof, dtype=complex)
    right_state[right.qset_indices] = q_cb[physical.n_qset_left : physical.n_qset_left + physical.n_qset_right]
    right_bset = np.zeros(right.n_bset, dtype=complex)
    right_bset[physical.bset_map] = bset_cb
    right_state[right.bset_indices] = right_bset
    right_ddot = np.zeros(right.ndof, dtype=complex)
    right_ddot[right.qset_indices] = q_cb_ddot[physical.n_qset_left : physical.n_qset_left + physical.n_qset_right]
    right_bset_ddot = np.zeros(right.n_bset, dtype=complex)
    right_bset_ddot[physical.bset_map] = q_cb_ddot[physical.bset_slice]
    right_ddot[right.bset_indices] = right_bset_ddot

    assert recovered["bset"].shape == (34,)
    assert expanded["bset"].shape == (34,)
    assert np.allclose(recovered["bset"], expanded["bset"])
    assert recovered["left_force"].shape == (34,)
    assert recovered["right_force"].shape == (34,)
    assert recovered["left_displacement"].shape[0] == left.displacement_otm.shape[0]
    assert recovered["right_displacement"].shape[0] == right.displacement_otm.shape[0]
    assert _relative(bset_cb, recovered["bset"]) < 0.05
    assert _relative(recover_force(left, left_state, left_ddot), recovered["left_force"]) < 0.10
    assert _relative(recover_force(right, right_state, right_ddot), recovered["right_force"]) < 0.10
    assert np.linalg.norm(recovered["left_force"]) > 0.0
    assert np.linalg.norm(recovered["right_force"]) > 0.0


def test_cli_couple_solve_expand_recover(tmp_path):
    coupled = tmp_path / "coupled"
    solved = tmp_path / "solved"
    expanded = tmp_path / "expanded"
    recovered = tmp_path / "recovered"
    assert main(["couple", str(PLATE1), str(PLATE2), "--modes", "13", "--out", str(coupled)]) == 0
    assert not (coupled / "check.json").exists()
    status = main(
        [
            "solve",
            str(coupled),
            "--freq",
            str(FREQ_HZ),
            "--load-point",
            "tip",
            "--side",
            "right",
            "--out",
            str(solved),
        ]
    )
    assert status == 0
    assert (solved / "solution.npz").exists()
    solve_identity = json.loads((solved / "identity.json").read_text())
    assert solve_identity["kind"] == "solve"
    assert "passed" not in solve_identity
    assert main(["expand", str(solved), "--out", str(expanded)]) == 0
    expand_identity = json.loads((expanded / "identity.json").read_text())
    assert expand_identity["physical_bset"] == 34
    assert expand_identity["bset_norm"] > 0.0
    assert main(["recover", str(expanded), "--out", str(recovered)]) == 0
    recover_identity = json.loads((recovered / "identity.json").read_text())
    assert recover_identity["physical_bset"] == 34
    assert recover_identity["left_force_norm"] > 0.0
    assert recover_identity["right_force_norm"] > 0.0
    stored = np.load(recovered / "recovered.npz")
    assert stored["bset"].shape == (34,)
    assert stored["left_force"].shape == (34,)
    assert stored["right_force"].shape == (34,)

    model = read_coupled_model(coupled)
    again = recover_expanded(solved)
    library = recover_coupled_sides(
        model,
        np.load(solved / "solution.npz")["q_red"],
        np.load(solved / "solution.npz")["q_red_ddot"],
    )
    assert np.allclose(again["left_force"], library["left_force"])
    assert np.allclose(again["bset"], library["bset"])


def test_reduce_and_couple_check_only_when_requested(tmp_path, capsys):
    reduced = tmp_path / "reduced"
    assert main(["reduce", str(OUTBOARD), "--modes", "6", "--out", str(reduced)]) == 0
    assert not (reduced / "check.json").exists()
    unchecked = json.loads(capsys.readouterr().out)
    assert "passed" not in unchecked

    checked = tmp_path / "reduced_checked"
    assert main(["reduce", str(OUTBOARD), "--modes", "6", "--out", str(checked), "--check"]) == 0
    assert (checked / "check.json").exists()
    report = json.loads((checked / "check.json").read_text())
    assert report["passed"]
    captured = capsys.readouterr().out
    assert '"passed": true' in captured

    coupled = tmp_path / "coupled_checked"
    assert (
        main(["couple", str(PLATE1), str(PLATE2), "--modes", "13", "--out", str(coupled), "--check"])
        == 0
    )
    couple_report = json.loads((coupled / "check.json").read_text())
    assert couple_report["passed"]
    assert couple_report["reduced_dof"] < couple_report["craig_bampton_dof"]


def test_reduced_outboard_solve_recovers_force(tmp_path):
    reduced = tmp_path / "outboard_reduced"
    solved = tmp_path / "outboard_solved"
    recovered = tmp_path / "outboard_recovered"
    assert main(["reduce", str(OUTBOARD), "--modes", "6", "--out", str(reduced)]) == 0
    assert (
        main(
            [
                "solve",
                str(reduced),
                "--freq",
                "20",
                "--load-point",
                "boundary",
                "--out",
                str(solved),
            ]
        )
        == 0
    )
    expanded = expand_solution(solved)
    assert expanded["bset"].shape == (24,)
    recovered_result = recover_expanded(solved)
    delivery = read_delivery(OUTBOARD)
    assert recovered_result["force"].shape[0] == delivery.force_ltm.shape[0]
    assert recovered_result["displacement"].shape[0] == delivery.displacement_otm.shape[0]
    assert main(["recover", str(solved), "--out", str(recovered)]) == 0
    identity = json.loads((recovered / "identity.json").read_text())
    assert identity["physical_bset"] == 24
    assert identity["force_norm"] > 0.0
