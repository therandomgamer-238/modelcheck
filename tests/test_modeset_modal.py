"""Modal properties and modal contributions of reduced Craig-Bampton models and coupled pairs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from modeset.cli import main
from modeset.couple import couple_deliveries, recover_coupled_sides
from modeset.delivery import read_delivery
from modeset.inspect import inspect_coupled_model, inspect_reduced_model, probe_coupled_model, probe_reduced_model
from modeset.recover import recover_force
from modeset.reduce import reduce_bset
from modeset.solve import solve_reduced_model

ROOT = Path(__file__).resolve().parents[1]
OUTBOARD = ROOT / "data" / "craig_bampton_deliveries" / "pyyeti_outboard"
PLATE1 = ROOT / "data" / "craig_bampton_deliveries" / "plate1_cb"
PLATE2 = ROOT / "data" / "craig_bampton_deliveries" / "plate2_cb"
LOSS = 0.02


def test_inspect_reduced_outboard_reports_modes_damping_and_mass_fraction():
    delivery = read_delivery(OUTBOARD)
    reduced = reduce_bset(delivery, 6)
    report = inspect_reduced_model(delivery, reduced, loss=LOSS, mode=1)
    values, _modes = eigh(reduced.stiffness, reduced.mass)
    frequencies = np.sqrt(np.clip(values, 0.0, None)) / (2.0 * np.pi)
    assert report["reduced_dof"] == 28
    assert report["physical_bset"] == 24
    assert report["damping_ratio"] == 0.5 * LOSS
    assert len(report["modes"]) == reduced.ndof
    assert np.allclose([row["frequency_hz"] for row in report["modes"]], frequencies)
    assert all(row["damping_ratio"] == 0.5 * LOSS for row in report["modes"])
    assert report["mass_fraction_sum"]
    for name, total in report["mass_fraction_sum"].items():
        assert abs(total - 1.0) < 1.0e-8, name
        assert abs(sum(row["mass_fraction"][name] for row in report["modes"]) - 1.0) < 1.0e-8
    shape = report["shape"]
    recovered = shape["recovered"]
    assert recovered["bset"].shape == (24,)
    assert recovered["force"].shape[0] == delivery.force_ltm.shape[0]
    assert recovered["displacement"].shape[0] == delivery.displacement_otm.shape[0]
    assert np.linalg.norm(recovered["force"]) > 0.0
    q_cb = reduced.transform @ report["mode_shapes"][:, 0]
    omega = 2.0 * np.pi * float(report["modes"][0]["frequency_hz"])
    assert np.allclose(recovered["force"], recover_force(delivery, q_cb, -(omega**2) * q_cb))


def test_probe_reduced_outboard_mode_contributions_recover_force():
    delivery = read_delivery(OUTBOARD)
    reduced = reduce_bset(delivery, 6)
    point = next(item for item in delivery.load_points if item.name == "boundary")
    report = probe_reduced_model(delivery, reduced, point, freq_hz=20.0, loss=LOSS)
    solved = solve_reduced_model(delivery, reduced, point, freq_hz=20.0, loss=LOSS)
    assert report["reconstruction_error"] < 1.0e-10
    assert np.allclose(report["q_red"], solved.q_red)
    assert report["bset"].shape == (24,)
    assert report["force"].shape[0] == delivery.force_ltm.shape[0]
    assert report["force_norm"] > 0.0
    assert abs(sum(row["load_point_fraction"] for row in report["modes"]) - 1.0) < 1.0e-8
    assert abs(sum(row["bset_fraction"] for row in report["modes"]) - 1.0) < 1.0e-8
    assert abs(sum(row["force_fraction"] for row in report["modes"]) - 1.0) < 1.0e-8
    q_cb = reduced.transform @ solved.q_red
    q_cb_ddot = reduced.transform @ solved.q_red_ddot
    assert np.allclose(report["force"], recover_force(delivery, q_cb, q_cb_ddot))


def test_inspect_and_probe_coupled_pair_recover_interface_force():
    left = read_delivery(PLATE1)
    right = read_delivery(PLATE2)
    coupled = couple_deliveries(left, right, 13)
    inspected = inspect_coupled_model(coupled, loss=LOSS, mode=1)
    assert inspected["reduced_dof"] == 37
    assert inspected["physical_bset"] == 34
    assert inspected["interface_modes"] < inspected["physical_bset"]
    for total in inspected["mass_fraction_sum"].values():
        assert abs(total - 1.0) < 1.0e-8
    shape = inspected["shape"]["recovered"]
    assert shape["bset"].shape == (34,)
    assert shape["left_force"].shape == (34,)
    assert shape["right_force"].shape == (34,)
    assert np.linalg.norm(shape["left_force"]) > 0.0
    library = recover_coupled_sides(
        coupled,
        inspected["mode_shapes"][:, 0],
        -(2.0 * np.pi * inspected["modes"][0]["frequency_hz"]) ** 2 * inspected["mode_shapes"][:, 0],
    )
    assert np.allclose(shape["left_force"], library["left_force"])
    assert np.allclose(shape["right_displacement"], library["right_displacement"])

    tip = next(point for point in right.load_points if point.name == "tip")
    probed = probe_coupled_model(coupled, tip, side="right", freq_hz=400.0, loss=LOSS)
    assert probed["reconstruction_error"] < 1.0e-10
    assert probed["physical_bset"] == 34
    assert probed["left_force"].shape == (34,)
    assert probed["right_force"].shape == (34,)
    assert probed["left_force_norm"] > 0.0
    assert probed["right_force_norm"] > 0.0
    assert abs(sum(row["left_force_fraction"] for row in probed["modes"]) - 1.0) < 1.0e-8
    assert abs(sum(row["right_force_fraction"] for row in probed["modes"]) - 1.0) < 1.0e-8
    recovered = recover_coupled_sides(coupled, probed["q_red"], -(2.0 * np.pi * 400.0) ** 2 * probed["q_red"])
    assert np.allclose(probed["left_force"], recovered["left_force"])
    assert np.allclose(probed["bset"], recovered["bset"])


def test_cli_modal_and_contribution_reduced_and_coupled(tmp_path, capsys):
    reduced = tmp_path / "reduced"
    coupled = tmp_path / "coupled"
    modal_out = tmp_path / "modal"
    contribution_out = tmp_path / "contribution"
    assert main(["reduce", str(OUTBOARD), "--modes", "6", "--out", str(reduced)]) == 0
    capsys.readouterr()
    assert main(["modal", str(reduced), "--mode", "1", "--out", str(modal_out)]) == 0
    modal_text = capsys.readouterr().out
    assert "frequency_hz" in modal_text
    assert "damping" in modal_text
    assert "mass_fraction_sum" in modal_text
    assert "force_norm=" in modal_text
    stored = json.loads((modal_out / "modal.json").read_text())
    assert stored["physical_bset"] == 24
    assert stored["shape"]["force_norm"] > 0.0
    arrays = np.load(modal_out / "modal.npz")
    assert arrays["mode_shapes"].shape == (28, 28)
    assert arrays["shape_bset"].shape == (24,)
    assert arrays["shape_force"].shape[0] > 0

    assert (
        main(
            [
                "contribution",
                str(reduced),
                "--freq",
                "20",
                "--load-point",
                "boundary",
                "--out",
                str(contribution_out),
            ]
        )
        == 0
    )
    contribution_text = capsys.readouterr().out
    assert "reconstruction_error=" in contribution_text
    assert "force_norm=" in contribution_text
    contribution_report = json.loads((contribution_out / "contribution.json").read_text())
    assert contribution_report["physical_bset"] == 24
    assert contribution_report["force_norm"] > 0.0
    assert contribution_report["reconstruction_error"] < 1.0e-10
    contribution_arrays = np.load(contribution_out / "contribution.npz")
    assert contribution_arrays["bset"].shape == (24,)
    assert contribution_arrays["force"].shape[0] > 0

    assert main(["couple", str(PLATE1), str(PLATE2), "--modes", "13", "--out", str(coupled)]) == 0
    capsys.readouterr()
    assert main(["modal", str(coupled), "--mode", "2"]) == 0
    coupled_modal = capsys.readouterr().out
    assert "physical_bset=34" in coupled_modal
    assert "left_force_norm=" in coupled_modal
    assert "right_force_norm=" in coupled_modal
    assert (
        main(
            [
                "contribution",
                str(coupled),
                "--freq",
                "400",
                "--load-point",
                "tip",
                "--side",
                "right",
            ]
        )
        == 0
    )
    coupled_contribution = capsys.readouterr().out
    assert "left_force_norm=" in coupled_contribution
    assert "right_force_norm=" in coupled_contribution
    assert "physical_bset=34" in coupled_contribution


def test_cli_modal_delivery_and_pair_without_running_check(tmp_path, capsys):
    assert main(["modal", str(OUTBOARD), "--modes", "6", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "reduced"
    assert payload["physical_bset"] == 24
    assert "passed" not in payload

    assert main(["modal", str(PLATE1), str(PLATE2), "--modes", "13", "--json"]) == 0
    coupled = json.loads(capsys.readouterr().out)
    assert coupled["kind"] == "coupled"
    assert coupled["physical_bset"] == 34
    assert coupled["reduced_dof"] < 58
    assert "passed" not in coupled

    checked = tmp_path / "checked"
    assert main(["modal", str(OUTBOARD), "--modes", "6", "--check", "--out", str(checked)]) == 0
    captured = capsys.readouterr().out
    assert '"passed": true' in captured
