"""The packaged reader, reducer, recovery, and checker stay on the delivery path."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from modeset.check import check_delivery
from modeset.cli import main
from modeset.delivery import read_delivery
from modeset.recover import (
    expand_bset,
    project_load_point,
    recover_bset_displacement,
    recover_force,
)
from modeset.reduce import load_residual_interface_basis, nearest_bset_patch, reduce_bset, write_reduced_delivery

ROOT = Path(__file__).resolve().parents[1]
OUTBOARD = ROOT / "data" / "craig_bampton_deliveries" / "pyyeti_outboard"
PLATE = ROOT / "data" / "craig_bampton_deliveries" / "plate_large_bset"
SHOCKSAT = ROOT / "data" / "craig_bampton_deliveries" / "shocksat"


def test_outboard_reader_keeps_identities_and_recovery_tables():
    delivery = read_delivery(OUTBOARD)
    assert delivery.n_bset == 24
    assert delivery.n_qset == 22
    assert delivery.bset[0] == {"grid": 3, "component": 1}
    assert delivery.qset[0]["spoint"] == 1995001
    assert delivery.qset[-1]["spoint"] == 1995022
    assert delivery.displacement_otm is not None
    assert delivery.force_ltm is not None
    assert delivery.load_points[0].grid == 3
    assert delivery.load_points[1].where == "omitted interior degree of freedom"
    assert delivery.recovery[0] == {"grid": 1, "component": 1}


def test_outboard_reduction_recovers_physical_bset_displacement_and_force():
    delivery = read_delivery(OUTBOARD)
    reduced = reduce_bset(delivery, 6)
    assert reduced.ndof == 28
    q_red = np.linspace(0.05, 1.0, reduced.ndof)
    q_cb = expand_bset(reduced, q_red)
    bset = recover_bset_displacement(delivery, q_cb)
    assert bset.shape == (24,)
    assert np.allclose(bset, reduced.interface_basis @ q_red[delivery.n_qset :])
    force = recover_force(delivery, q_cb)
    assert force.shape[0] == delivery.force_ltm.shape[0]
    reduced_force = reduced.force_ltm @ q_red
    assert np.allclose(force, reduced_force)

    interior = delivery.load_points[1]
    force_cb = project_load_point(delivery, interior)
    force_red = project_load_point(delivery, interior, reduced)
    assert force_cb.shape == (delivery.ndof,)
    assert np.allclose(force_red, reduced.transform.T @ force_cb)
    assert reduced.displacement_otm.shape[1] == reduced.ndof


def test_plate_delivery_reduces_the_98_dof_bset():
    delivery = read_delivery(PLATE)
    assert delivery.n_bset == 98
    assert delivery.a_set_order == "Q-set, then B-set"
    assert delivery.displacement_otm is not None
    assert delivery.force_ltm_a is not None
    assert delivery.force_ltm_d is not None
    reduced = reduce_bset(delivery, 17)
    assert reduced.ndof == 41
    q_red = np.zeros(reduced.ndof)
    q_red[-1] = 1.0
    q_cb = expand_bset(reduced, q_red)
    bset = recover_bset_displacement(delivery, q_cb)
    assert np.linalg.norm(bset) > 0.0
    force = recover_force(delivery, q_cb, np.zeros_like(q_cb))
    assert force.shape == (98,)
    tip = delivery.load_points[0]
    assert tip.where == "omitted interior degree of freedom"
    force_cb = project_load_point(delivery, tip)
    force_red = project_load_point(delivery, tip, reduced)
    assert np.allclose(force_red, reduced.transform.T @ force_cb)
    assert reduced.displacement_otm is not None
    assert reduced.force_ltm_a is not None


def test_shocksat_reader_keeps_the_1716_dof_bset_and_force_ltm():
    delivery = read_delivery(SHOCKSAT)
    assert delivery.n_bset == 1716
    assert delivery.force_ltm_a is not None
    assert delivery.force_ltm_d is not None
    reduced = reduce_bset(delivery, 24)
    assert reduced.ndof == 72
    q_red = np.zeros(reduced.ndof)
    q_red[0] = 1.0
    q_cb = expand_bset(reduced, q_red)
    force = recover_force(delivery, q_cb, np.zeros_like(q_cb))
    assert force.shape == (1716,)
    kept = reduce_bset(delivery, 24, keep_physical=[(1020300, component) for component in range(1, 7)])
    assert kept.ndof == 78
    assert kept.kept_physical_indices.size == 6


def test_outboard_checker_recovers_force_and_passes():
    delivery = read_delivery(OUTBOARD)
    report = check_delivery(delivery, 6, cutoff_hz=50.0)
    assert report.passed
    recovery = next(case for case in report.cases if case.name == "recovery")
    assert recovery.detail["force"].startswith("load transformation")
    assert all("force_frf_rms_error" in item for item in recovery.detail["load_points"])
    modes = next(case for case in report.cases if case.name == "modes")
    assert modes.detail["min_mac"] >= 0.95
    baselines = next(case for case in report.cases if case.name == "baselines")
    assert "polynomial_interface_frequency_error" in baselines.detail


def test_plate_checker_recovers_tip_load_and_interface_force():
    delivery = read_delivery(PLATE)
    report = check_delivery(delivery, 17)
    assert report.passed
    recovery = next(case for case in report.cases if case.name == "recovery")
    assert recovery.detail["force"].startswith("load transformation")
    names = {item["load_point"]["name"] for item in recovery.detail["load_points"]}
    assert names == {"tip", "interface"}
    assert all("force_frf_rms_error" in item for item in recovery.detail["load_points"])
    modes = next(case for case in report.cases if case.name == "modes")
    assert modes.detail["min_mac"] >= 0.95
    baselines = next(case for case in report.cases if case.name == "baselines")
    assert baselines.passed
    assert baselines.detail["polynomial_interface_coordinates"] > baselines.detail["rigid_interface_coordinates"]


def test_shocksat_checker_compares_elastic_modes_and_recovers_force_path():
    delivery = read_delivery(SHOCKSAT)
    report = check_delivery(delivery, 24, cutoff_hz=150.0)
    modes = next(case for case in report.cases if case.name == "modes")
    assert modes.passed
    assert modes.detail["compared_modes"] >= 8
    assert modes.detail["max_frequency_error"] < 0.01
    assert modes.detail["full_frequencies_hz"][0] > 50.0
    recovery = next(case for case in report.cases if case.name == "recovery")
    assert recovery.detail["force"].startswith("load transformation")
    assert recovery.detail["bset_displacement"].startswith("expanded")
    assert all("force_frf_rms_error" in item for item in recovery.detail["load_points"])
    identities = next(case for case in report.cases if case.name == "identities")
    assert identities.passed
    assert identities.detail["bset_count"] == 1716
    assert modes.detail["min_mac"] >= 0.95
    baselines = next(case for case in report.cases if case.name == "baselines")
    assert "polynomial_interface_frequency_error" in baselines.detail


def test_shocksat_physical_patch_recovers_local_force():
    delivery = read_delivery(SHOCKSAT)
    assert delivery.default_patch_grids == 81
    assert delivery.default_load_residual is None
    patch = nearest_bset_patch(delivery, 81)
    assert len({grid for grid, _component in patch}) == 81
    report = check_delivery(delivery, 24, cutoff_hz=150.0)
    assert report.passed
    assert report.reduced_dof == 558
    recovery = next(case for case in report.cases if case.name == "recovery")
    boundary = next(item for item in recovery.detail["load_points"] if item["load_point"]["name"] == "boundary")
    interior = next(item for item in recovery.detail["load_points"] if item["load_point"]["name"] == "interior")
    assert boundary["force_frf_rms_error"] < 0.10
    assert interior["force_frf_rms_error"] < 0.10
    assert recovery.detail["force"].startswith("load transformation")
    assert recovery.detail["bset_displacement"].startswith("expanded")
    residual = check_delivery(delivery, 24, cutoff_hz=150.0, patch_grids=0, load_residual="boundary")
    assert residual.reduced_dof == 73
    residual_recovery = next(case for case in residual.cases if case.name == "recovery")
    residual_boundary = next(
        item for item in residual_recovery.detail["load_points"] if item["load_point"]["name"] == "boundary"
    )
    residual_interior = next(
        item for item in residual_recovery.detail["load_points"] if item["load_point"]["name"] == "interior"
    )
    assert residual_boundary["force_frf_rms_error"] < 0.10
    assert residual_interior["force_frf_rms_error"] < 0.10
    basis = load_residual_interface_basis(delivery, 24)
    assert basis.shape == (1716, 25)


def test_cli_reduce_writes_matrices_and_identities(tmp_path):
    out = tmp_path / "reduced"
    status = main(["reduce", str(OUTBOARD), "--modes", "6", "--out", str(out)])
    assert status == 0
    assert (out / "reduced.op4").exists()
    assert (out / "identity.json").exists()
    delivery = read_delivery(OUTBOARD)
    reduced = reduce_bset(delivery, 6)
    write_reduced_delivery(delivery, reduced, tmp_path / "again")
    identity = (tmp_path / "again" / "identity.json").read_text()
    assert "Physical B-set displacement" in identity
    assert "load transformation" in identity


def test_published_method_suite_and_license_notices_are_in_the_repo():
    assert (ROOT / "packages" / "modeset" / "LICENSE").exists()
    assert (ROOT / "packages" / "modeset" / "NOTICE.md").exists()
    assert (ROOT / "papers" / "reducing_the_craig_bampton_bset.tex").exists()
    assert (ROOT / "docs" / "modeset-suite-results.md").exists()
    assert (ROOT / "docs" / "delivery-licenses.md").exists()
    assert (ROOT / "data" / "craig_bampton_deliveries" / "pyyeti_outboard" / "LICENSE.pyyeti.txt").exists()
    assert (ROOT / "data" / "craig_bampton_deliveries" / "shocksat" / "NOTICE.md").exists()
    assert (ROOT / "data" / "craig_bampton_deliveries" / "plate_large_bset" / "NOTICE.md").exists()
    assert (ROOT / "data" / "craig_bampton_deliveries" / "plate1_cb" / "NOTICE.md").exists()
    assert (ROOT / "data" / "craig_bampton_deliveries" / "plate2_cb" / "NOTICE.md").exists()
