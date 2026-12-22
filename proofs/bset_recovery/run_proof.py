"""Run the B-set reduction and recovery proof and write the metrics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from proofs.bset_recovery.model import build_two_plate_model
from proofs.bset_recovery.reduce import (
    build_craig_bampton,
    characteristic_constraint_basis,
    expand_reduced_state,
    harmonic_response,
    modal_solution,
    net_interface_force,
    pair_modes,
    polynomial_interface_basis,
    recover_interface_force,
    reduce_with_basis,
    rigid_interface_basis,
    sparse_modal_solution,
)

OUT = Path(__file__).resolve().parent / "results.json"
N_COMPARE = 8
ZETA = 0.01
GATE = {
    "max_frequency_error": 0.01,
    "min_mac": 0.95,
    "frf_vs_craig_bampton_normalized_rms_error": 0.05,
    "median_bset_displacement_error": 0.05,
    "median_net_force_error": 0.05,
    "median_nodal_force_error": 0.10,
}


def _relative_error(reference: np.ndarray, value: np.ndarray) -> float:
    denom = float(np.linalg.norm(reference))
    if denom == 0.0:
        return float(np.linalg.norm(value))
    return float(np.linalg.norm(value - reference) / denom)


def _frf_errors(freq: np.ndarray, reference: np.ndarray, value: np.ndarray) -> dict[str, float]:
    """Band error of the complex tip FRF, normalized by the full-model response.

    Pointwise relative error is not used. Near an antiresonance the tip motion
    is small, and a small absolute miss becomes a large percentage.
    """
    denom = float(np.linalg.norm(reference))
    mag_ref = np.abs(reference)
    peak_ref = float(freq[int(np.argmax(mag_ref))])
    peak_val = float(freq[int(np.argmax(np.abs(value)))])
    return {
        "normalized_rms_error": float(np.linalg.norm(value - reference) / denom),
        "peak_frequency_error_hz": abs(peak_val - peak_ref),
        "peak_magnitude_error": abs(float(np.max(np.abs(value))) - float(np.max(mag_ref))) / float(np.max(mag_ref)),
    }


def _evaluate_reduced(
    *,
    name: str,
    model,
    cb,
    reduced,
    full_freq,
    full_modes,
    full_tip,
    full_bset,
    full_force,
    cb_tip: np.ndarray,
    freq_hz: np.ndarray,
    omega: np.ndarray,
    alpha: float,
    tip_force_full: np.ndarray,
) -> dict:
    t0 = time.perf_counter()
    for _ in range(40):
        freq, modes = modal_solution(reduced.mass, reduced.stiffness, N_COMPARE + 4)
    solve_s = (time.perf_counter() - t0) / 40.0
    physical_modes = reduced.transform @ modes
    macs, pairing = pair_modes(full_modes, physical_modes, N_COMPARE)
    paired_freq = freq[pairing]
    freq_error = np.abs(paired_freq - full_freq[:N_COMPARE]) / full_freq[:N_COMPARE]

    tip_force_red = reduced.transform.T @ tip_force_full
    tip = np.zeros(freq_hz.size, dtype=complex)
    bset = np.zeros((cb.n_interface, freq_hz.size), dtype=complex)
    force = np.zeros((cb.n_interface, freq_hz.size), dtype=complex)
    for i, w in enumerate(omega):
        q = harmonic_response(reduced.mass, reduced.stiffness, tip_force_red, float(w), alpha)
        q_ddot = -(w**2) * q
        u = reduced.transform @ q
        tip[i] = u[model.tip_dof]
        q_cb = expand_reduced_state(reduced, cb, q)
        q_cb_ddot = expand_reduced_state(reduced, cb, q_ddot)
        bset[:, i] = q_cb[cb.bset]
        force[:, i] = recover_interface_force(cb, q_cb, q_cb_ddot)

    bset_err = []
    nodal_err = []
    net_err = []
    mag = np.abs(full_tip)
    floor = 0.01 * float(np.max(mag))
    for i in range(freq_hz.size):
        if mag[i] < floor:
            continue
        bset_err.append(_relative_error(full_bset[:, i], bset[:, i]))
        nodal_err.append(_relative_error(full_force[:, i], force[:, i]))
        net_err.append(_relative_error(net_interface_force(model, full_force[:, i]), net_interface_force(model, force[:, i])))

    frf = _frf_errors(freq_hz, full_tip, tip)
    frf_vs_cb = _frf_errors(freq_hz, cb_tip, tip)
    metrics = {
        "name": name,
        "ndof": reduced.ndof,
        "interface_coordinates": reduced.n_interface_kept,
        "modal_solve_s": solve_s,
        "max_frequency_error": float(np.max(freq_error)),
        "frequency_error": freq_error.tolist(),
        "frequencies_hz": paired_freq.tolist(),
        "min_mac": float(np.min(macs)),
        "mac": macs.tolist(),
        "frf": frf,
        "frf_vs_craig_bampton": frf_vs_cb,
        "median_bset_displacement_error": float(np.median(bset_err)),
        "median_nodal_force_error": float(np.median(nodal_err)),
        "median_net_force_error": float(np.median(net_err)),
        "tip_frf_real": np.real(tip).tolist(),
        "tip_frf_imag": np.imag(tip).tolist(),
    }
    metrics["passes_gate"] = bool(
        metrics["max_frequency_error"] <= GATE["max_frequency_error"]
        and metrics["min_mac"] >= GATE["min_mac"]
        and metrics["frf_vs_craig_bampton"]["normalized_rms_error"] <= GATE["frf_vs_craig_bampton_normalized_rms_error"]
        and metrics["median_bset_displacement_error"] <= GATE["median_bset_displacement_error"]
        and metrics["median_net_force_error"] <= GATE["median_net_force_error"]
        and metrics["median_nodal_force_error"] <= GATE["median_nodal_force_error"]
    )
    return metrics


def main(ny: int = 16, nx_half: int = 24, out: Path = OUT) -> None:
    model = build_two_plate_model(ny=ny, nx_half=nx_half)
    t0 = time.perf_counter()
    full_freq, full_modes = sparse_modal_solution(model.mass, model.stiffness, N_COMPARE + 4)
    full_modal_s = time.perf_counter() - t0

    f_cut = 2.0 * float(full_freq[N_COMPARE - 1])
    # Keep enough fixed-interface modes to cover twice the comparison band.
    n_modes_each = 12
    t0 = time.perf_counter()
    cb = build_craig_bampton(model, n_modes_each)
    cb_build_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(40):
        cb_freq, cb_modes = modal_solution(cb.mass, cb.stiffness, N_COMPARE + 4)
    cb_modal_s = (time.perf_counter() - t0) / 40.0
    cb_physical = cb.transform @ cb_modes
    cb_macs, cb_pair = pair_modes(full_modes, cb_physical, N_COMPARE)
    cb_freq_error = np.abs(cb_freq[cb_pair] - full_freq[:N_COMPARE]) / full_freq[:N_COMPARE]

    alpha = 2.0 * ZETA * (2.0 * np.pi * float(full_freq[0]))
    f_max = 1.15 * float(full_freq[N_COMPARE - 1])
    freq_hz = np.linspace(0.4 * float(full_freq[0]), f_max, 90)
    omega = 2.0 * np.pi * freq_hz
    tip_force = np.zeros(model.ndof_full)
    tip_force[model.tip_dof] = 1.0

    full_tip = np.zeros(freq_hz.size, dtype=complex)
    full_bset = np.zeros((cb.n_interface, freq_hz.size), dtype=complex)
    full_force = np.zeros((cb.n_interface, freq_hz.size), dtype=complex)
    # Full-model interface force on plate 1, from the plate-1 rows of M and K.
    from proofs.bset_recovery.reduce import _substructure_dofs

    dofs1 = _substructure_dofs(model, model.plate1_nodes)
    local = {int(dof): i for i, dof in enumerate(dofs1)}
    b_local = np.array([local[int(dof)] for dof in cb.interface_full_dofs], dtype=int)
    k1 = model.stiffness[dofs1][:, dofs1]
    m1 = model.mass[dofs1][:, dofs1]

    t0 = time.perf_counter()
    for i, w in enumerate(omega):
        dynamic = model.stiffness + 1j * alpha * float(w) * model.mass - (float(w) ** 2) * model.mass
        u = sparse_solve(dynamic, tip_force)
        full_tip[i] = u[model.tip_dof]
        full_bset[:, i] = u[cb.interface_full_dofs]
        u1 = u[dofs1]
        # Undamped plate-1 residual at the cut. The LTM recovers this same force
        # from Craig-Bampton accelerations and B-set displacements.
        force1 = (k1 @ u1) - (float(w) ** 2) * (m1 @ u1)
        full_force[:, i] = force1[b_local]
    full_frf_s = time.perf_counter() - t0

    # Craig-Bampton recovery baseline, using the same LTM path.
    cb_tip = np.zeros(freq_hz.size, dtype=complex)
    cb_bset = np.zeros_like(full_bset)
    cb_force = np.zeros_like(full_force)
    cb_force_vec = cb.transform.T @ tip_force
    for i, w in enumerate(omega):
        q = harmonic_response(cb.mass, cb.stiffness, cb_force_vec, float(w), alpha)
        u = cb.transform @ q
        cb_tip[i] = u[model.tip_dof]
        cb_bset[:, i] = q[cb.bset]
        cb_force[:, i] = recover_interface_force(cb, q, -(w**2) * q)

    cb_bset_err = []
    cb_nodal_err = []
    cb_net_err = []
    mag = np.abs(full_tip)
    floor = 0.01 * float(np.max(mag))
    for i in range(freq_hz.size):
        if mag[i] < floor:
            continue
        cb_bset_err.append(_relative_error(full_bset[:, i], cb_bset[:, i]))
        cb_nodal_err.append(_relative_error(full_force[:, i], cb_force[:, i]))
        cb_net_err.append(
            _relative_error(net_interface_force(model, full_force[:, i]), net_interface_force(model, cb_force[:, i]))
        )

    cases = []
    rigid = reduce_with_basis(cb, rigid_interface_basis(model), "rigid interface")
    poly = reduce_with_basis(cb, polynomial_interface_basis(model), "polynomial interface")
    for reduced in (rigid, poly):
        cases.append(
            _evaluate_reduced(
                name=reduced.name,
                model=model,
                cb=cb,
                reduced=reduced,
                full_freq=full_freq,
                full_modes=full_modes,
                full_tip=full_tip,
                full_bset=full_bset,
                full_force=full_force,
                cb_tip=cb_tip,
                freq_hz=freq_hz,
                omega=omega,
                alpha=alpha,
                tip_force_full=tip_force,
            )
        )

    cc_counts = [3, 6, 9, 12, 18, 24, cb.n_interface]
    cc_basis_all = characteristic_constraint_basis(cb, cb.n_interface)
    for count in cc_counts:
        reduced = reduce_with_basis(cb, cc_basis_all[:, :count], f"characteristic constraint, {count} modes")
        cases.append(
            _evaluate_reduced(
                name=reduced.name,
                model=model,
                cb=cb,
                reduced=reduced,
                full_freq=full_freq,
                full_modes=full_modes,
                full_tip=full_tip,
                full_bset=full_bset,
                full_force=full_force,
                cb_tip=cb_tip,
                freq_hz=freq_hz,
                omega=omega,
                alpha=alpha,
                tip_force_full=tip_force,
            )
        )

    passing = [case for case in cases if case["name"].startswith("characteristic constraint") and case["passes_gate"]]
    selected = min(passing, key=lambda case: case["interface_coordinates"]) if passing else None
    gate_passed = bool(
        selected is not None
        and selected["ndof"] < cb.ndof
        and selected["modal_solve_s"] < cb_modal_s
    )

    result = {
        "model": {
            "description": "Two plane-stress plates, clamped at x=0, shared vertical interface",
            "full_dof": model.ndof_full,
            "interface_dof": cb.n_interface,
            "craig_bampton_dof": cb.ndof,
            "fixed_interface_modes_each": n_modes_each,
            "comparison_modes": N_COMPARE,
            "frequency_cutoff_hz": f_cut,
            "damping_ratio_near_first_mode": ZETA,
        },
        "timing_s": {
            "full_modal": full_modal_s,
            "craig_bampton_build": cb_build_s,
            "craig_bampton_modal": cb_modal_s,
            "full_frf_sweep": full_frf_s,
        },
        "full_frequencies_hz": full_freq[:N_COMPARE].tolist(),
        "craig_bampton": {
            "max_frequency_error": float(np.max(cb_freq_error)),
            "min_mac": float(np.min(cb_macs)),
            "frf": _frf_errors(freq_hz, full_tip, cb_tip),
            "median_bset_displacement_error": float(np.median(cb_bset_err)),
            "median_nodal_force_error": float(np.median(cb_nodal_err)),
            "median_net_force_error": float(np.median(cb_net_err)),
            "modal_solve_s": cb_modal_s,
            "ndof": cb.ndof,
        },
        "gate": GATE,
        "cases": [{k: v for k, v in case.items() if k not in {"tip_frf_real", "tip_frf_imag"}} for case in cases],
        "selected": None if selected is None else selected["name"],
        "gate_passed": gate_passed,
        "frequency_hz": freq_hz.tolist(),
        "full_tip_frf_mag": np.abs(full_tip).tolist(),
        "craig_bampton_tip_frf_mag": np.abs(cb_tip).tolist(),
        "case_tip_frf_mag": {case["name"]: np.hypot(case["tip_frf_real"], case["tip_frf_imag"]).tolist() for case in cases},
    }
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("model", "timing_s", "craig_bampton", "selected", "gate_passed")}, indent=2))
    for case in result["cases"]:
        print(
            f"{case['name']}: ndof={case['ndof']} "
            f"df={case['max_frequency_error']:.4%} mac={case['min_mac']:.4f} "
            f"frf_full={case['frf']['normalized_rms_error']:.4%} "
            f"frf_cb={case['frf_vs_craig_bampton']['normalized_rms_error']:.4%} "
            f"ub={case['median_bset_displacement_error']:.4%} "
            f"fnode={case['median_nodal_force_error']:.4%} "
            f"fnet={case['median_net_force_error']:.4%} "
            f"pass={case['passes_gate']}"
        )


def sparse_solve(matrix, rhs):
    from scipy.sparse.linalg import spsolve

    return spsolve(matrix.tocsc(), rhs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the B-set reduction and recovery proof.")
    parser.add_argument("--ny", type=int, default=16, help="Elements across the plate height.")
    parser.add_argument("--nx-half", type=int, default=24, help="Elements along each plate.")
    parser.add_argument("--out", type=Path, default=OUT, help="Where to write the metrics.")
    args = parser.parse_args()
    main(ny=args.ny, nx_half=args.nx_half, out=args.out)
