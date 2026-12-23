"""Native two-delivery Craig-Bampton coupling."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from modeset.cli import main
from modeset.couple import (
    assemble_craig_bampton,
    bset_compatibility_error,
    check_coupled_deliveries,
    couple_deliveries,
    expand_coupled_bset,
    expand_coupled_sides,
    recover_coupled_force,
    recover_coupled_sides,
)
from modeset.delivery import read_delivery
from modeset.solve import read_coupled_model, recover_expanded, solve_coupled_model

ROOT = Path(__file__).resolve().parents[1]
PLATE1 = ROOT / "data" / "craig_bampton_deliveries" / "plate1_cb"
PLATE2 = ROOT / "data" / "craig_bampton_deliveries" / "plate2_cb"
OUTBOARD = ROOT / "data" / "craig_bampton_deliveries" / "pyyeti_outboard"
GRID_OFFSET = 10000


def _remap_grid(grid: int, offset: int = GRID_OFFSET) -> int:
    return int(grid) + int(offset)


def write_remapped_delivery(source: Path, destination: Path, offset: int = GRID_OFFSET) -> Path:
    """Copy a delivery and renumber every grid ID so the B-set no longer matches the source."""
    destination.mkdir(parents=True, exist_ok=True)
    delivery = read_delivery(source)
    for path in source.iterdir():
        if path.suffix.lower() == ".op4":
            shutil.copy2(path, destination / path.name)
    identity = {
        "source": f"grid-renumbered copy of {delivery.source}",
        "a_set_order": delivery.a_set_order,
        "bset": [
            {"grid": _remap_grid(item["grid"], offset), "component": int(item["component"])}
            for item in delivery.bset
        ],
        "qset": list(delivery.qset),
        "bset_indices": delivery.bset_indices.tolist(),
        "recovery": [
            {"grid": _remap_grid(item["grid"], offset), "component": int(item["component"])}
            for item in delivery.recovery
        ],
        "load_points": [
            {
                "name": point.name,
                "grid": _remap_grid(point.grid, offset),
                "component": point.component,
                "where": point.where,
                "recovery_row": point.recovery_row,
            }
            for point in delivery.load_points
        ],
        "grids": {
            str(_remap_grid(grid, offset)): xyz for grid, xyz in delivery.grids.items()
        },
    }
    (destination / "identity.json").write_text(json.dumps(identity, indent=2))
    return destination


def write_grid_map(path: Path, left_grids: list[int], offset: int = GRID_OFFSET) -> Path:
    payload = {"grids": {str(grid): _remap_grid(grid, offset) for grid in left_grids}}
    path.write_text(json.dumps(payload, indent=2))
    return path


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
    assert report["interface_modes"] < report["physical_bset"]
    assert report["reduced_below_full_bset"]
    assert report["max_frequency_error"] < 0.01
    assert report["bset_displacement_relative_error"] < 0.05
    assert report["left_force_relative_error"] < 0.10
    assert report["right_force_relative_error"] < 0.10
    assert report["bset_compatibility_error"] <= 1.0e-10
    coupled = couple_deliveries(left, right, 13)
    assert coupled.n_interface_kept == 13
    assert coupled.interface_basis.shape == (34, 13)
    assert coupled.ndof == left.n_qset + right.n_qset + 13
    q_red = np.zeros(coupled.ndof)
    q_red[-1] = 1.0
    bset = expand_coupled_bset(coupled, q_red)
    assert bset.shape == (34,)
    assert np.linalg.norm(bset) > 0.0
    recovered = recover_coupled_sides(coupled, q_red, np.zeros_like(q_red))
    assert recovered["bset"].shape == (34,)
    assert recovered["left_displacement"].shape[0] == left.displacement_otm.shape[0]
    assert recovered["right_displacement"].shape[0] == right.displacement_otm.shape[0]
    force = recover_coupled_force(coupled, q_red, np.zeros_like(q_red), side="left")
    assert force.shape == (34,)
    assert recovered["left_force"].shape == (34,)
    assert recovered["right_force"].shape == (34,)
    assert bset_compatibility_error(coupled, q_red) <= 1.0e-12


def test_coupled_reduction_rejects_the_full_interface_set():
    left = read_delivery(PLATE1)
    right = read_delivery(PLATE2)
    try:
        couple_deliveries(left, right, left.n_bset)
    except ValueError as exc:
        assert "fewer interface modes" in str(exc)
    else:
        raise AssertionError("coupled reduction should keep fewer modes than the physical B-set")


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
    identity = json.loads((out / "identity.json").read_text())
    assert identity["interface_modes"] == 13
    assert identity["physical_bset"] == 34
    assert identity["reduced_below_full_bset"]
    assert not (out / "check.json").exists()
    report = tmp_path / "couple_check.json"
    status = main(["check-couple", str(PLATE1), str(PLATE2), "--modes", "13", "--out", str(report)])
    assert status == 0
    assert report.exists()


def test_bset_map_couples_deliveries_with_different_grid_ids(tmp_path):
    left = read_delivery(PLATE1)
    remapped_dir = write_remapped_delivery(PLATE2, tmp_path / "plate2_renumbered")
    right = read_delivery(remapped_dir)
    left_grids = sorted({int(item["grid"]) for item in left.bset})
    right_grids = sorted({int(item["grid"]) for item in right.bset})
    assert left_grids != right_grids
    try:
        assemble_craig_bampton(left, right)
    except ValueError as exc:
        assert "B-set map" in str(exc)
    else:
        raise AssertionError("deliveries with different grid IDs should need a B-set map")

    grid_map = {str(grid): grid + GRID_OFFSET for grid in left_grids}
    physical = assemble_craig_bampton(left, right, {"grids": grid_map})
    assert physical.n_bset == 34
    coupled = couple_deliveries(left, right, 13, {"grids": grid_map})
    assert coupled.n_interface_kept < coupled.physical.n_bset
    q_red = np.zeros(coupled.ndof)
    q_red[-1] = 1.0
    expanded = expand_coupled_sides(coupled, q_red)
    left_bset = expanded["left_cb"][left.bset_indices]
    right_bset = expanded["right_cb"][right.bset_indices]
    mapped_right = right_bset[coupled.physical.bset_map]
    assert np.allclose(left_bset, mapped_right)
    assert bset_compatibility_error(coupled, q_red) <= 1.0e-12
    recovered = recover_coupled_sides(coupled, q_red, np.zeros_like(q_red))
    assert recovered["bset"].shape == (34,)
    assert recovered["left_force"].shape == (34,)
    assert recovered["right_force"].shape == (34,)
    report = check_coupled_deliveries(left, right, 13, {"grids": grid_map})
    assert report["passed"]
    assert report["interface_modes"] < report["physical_bset"]


def test_real_nastran_pair_uses_bset_map(tmp_path):
    left = read_delivery(OUTBOARD)
    remapped_dir = write_remapped_delivery(OUTBOARD, tmp_path / "outboard_renumbered")
    right = read_delivery(remapped_dir)
    assert left.source.startswith("pyYeti outboard")
    left_grids = sorted({int(item["grid"]) for item in left.bset})
    right_grids = sorted({int(item["grid"]) for item in right.bset})
    assert left_grids == [3, 11, 19, 27]
    assert right_grids == [grid + GRID_OFFSET for grid in left_grids]
    try:
        couple_deliveries(left, right, 6)
    except ValueError as exc:
        assert "B-set" in str(exc)
    else:
        raise AssertionError("real Nastran deliveries with different grid IDs should need a map")

    map_path = write_grid_map(tmp_path / "outboard_bset_map.json", left_grids)
    coupled_dir = tmp_path / "outboard_coupled"
    status = main(
        [
            "couple",
            str(OUTBOARD),
            str(remapped_dir),
            "--modes",
            "6",
            "--bset-map",
            str(map_path),
            "--out",
            str(coupled_dir),
        ]
    )
    assert status == 0
    assert not (coupled_dir / "check.json").exists()
    identity = json.loads((coupled_dir / "identity.json").read_text())
    assert identity["interface_modes"] == 6
    assert identity["physical_bset"] == 24
    assert identity["reduced_below_full_bset"]
    assert identity["bset_pairs"][0]["left_grid"] == 3
    assert identity["bset_pairs"][0]["right_grid"] == 3 + GRID_OFFSET

    model = read_coupled_model(coupled_dir)
    assert model.n_interface_kept == 6
    assert model.physical.n_bset == 24
    point = next(item for item in left.load_points if item.name == "boundary")
    solved = solve_coupled_model(model, point, side="left", freq_hz=20.0, loss=0.02)
    recovered = recover_coupled_sides(model, solved.q_red, solved.q_red_ddot)
    assert recovered["bset"].shape == (24,)
    assert recovered["left_force"].shape[0] == left.force_ltm.shape[0]
    assert recovered["right_force"].shape[0] == right.force_ltm.shape[0]
    assert recovered["left_displacement"].shape[0] == left.displacement_otm.shape[0]
    assert recovered["right_displacement"].shape[0] == right.displacement_otm.shape[0]
    assert np.linalg.norm(recovered["left_force"]) > 0.0
    assert np.linalg.norm(recovered["right_force"]) > 0.0
    assert bset_compatibility_error(model, solved.q_red) <= 1.0e-10

    same_ids = couple_deliveries(left, left, 6)
    mapped = couple_deliveries(left, right, 6, map_path)
    assert np.allclose(same_ids.mass, mapped.mass)
    assert np.allclose(same_ids.stiffness, mapped.stiffness)

    solved_dir = tmp_path / "outboard_solve"
    recovered_dir = tmp_path / "outboard_recover"
    assert (
        main(
            [
                "solve",
                str(coupled_dir),
                "--freq",
                "20",
                "--load-point",
                "boundary",
                "--side",
                "left",
                "--out",
                str(solved_dir),
            ]
        )
        == 0
    )
    assert main(["recover", str(solved_dir), "--out", str(recovered_dir)]) == 0
    cli_recovered = recover_expanded(solved_dir)
    assert cli_recovered["physical_bset"] == 24
    assert cli_recovered["left_force_norm"] > 0.0
    assert cli_recovered["right_force_norm"] > 0.0
