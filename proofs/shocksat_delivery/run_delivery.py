"""Read the ShockSat Craig-Bampton delivery and reduce its B-set."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pyyeti.nastran import op4
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "data" / "craig_bampton_deliveries" / "shocksat"
OUT = Path(__file__).resolve().parent / "delivery_results.json"
LOSS = 0.02
# 24 interface modes hold frequency and displacement. Local B-set force from a
# load applied on the interface needs 1016 of the 1716 characteristic modes.
DISPLACEMENT_MODES = 24
FORCE_MODES = 1016


def _matrix(store: dict, name: str) -> np.ndarray:
    value = store[name]
    matrix = value[0] if isinstance(value, tuple) else value
    return np.asarray(matrix, dtype=float)


def load_delivery() -> dict:
    store = op4.load(DELIVERY / "shocksat.op4")
    identity = json.loads((DELIVERY / "identity.json").read_text())
    mass = _matrix(store, "mxx")
    stiffness = _matrix(store, "kxx")
    n_bset = len(identity["bset"])
    n_qset = len(identity["qset"])
    if mass.shape != (n_bset + n_qset, n_bset + n_qset):
        raise ValueError(f"unexpected A-set size {mass.shape}")
    q_mass = np.diag(mass[n_bset:, n_bset:])
    if not np.allclose(q_mass, 1.0, atol=1.0e-6):
        raise ValueError("Q-set mass is not mass-normalized; A-set order is not B-set then Q-set")
    return {
        "mass": mass,
        "stiffness": stiffness,
        "displacement_otm": _matrix(store, "mug1"),
        "force_ltm_a": _matrix(store, "ltm_a"),
        "force_ltm_d": _matrix(store, "ltm_d"),
        "identity": identity,
        "n_bset": n_bset,
        "n_qset": n_qset,
    }


def characteristic_basis(model: dict, n_keep: int) -> np.ndarray:
    n_bset = model["n_bset"]
    _, modes = eigh(model["stiffness"][:n_bset, :n_bset], model["mass"][:n_bset, :n_bset])
    return modes[:, :n_keep]


def reduce_delivery(model: dict, basis: np.ndarray) -> dict:
    n_bset = model["n_bset"]
    n_qset = model["n_qset"]
    n_keep = basis.shape[1]
    transform = np.zeros((n_bset + n_qset, n_qset + n_keep))
    transform[n_bset:, :n_qset] = np.eye(n_qset)
    transform[:n_bset, n_qset:] = basis
    return {
        "transform": transform,
        "mass": transform.T @ model["mass"] @ transform,
        "stiffness": transform.T @ model["stiffness"] @ transform,
        "basis": basis,
    }


def _solve(mass: np.ndarray, stiffness: np.ndarray, force: np.ndarray, omega: float) -> np.ndarray:
    dynamic = (1.0 + 1j * LOSS) * stiffness - (omega**2) * mass
    return np.linalg.solve(dynamic, force)


def frequency_check(model: dict, reduced: dict, cutoff_hz: float) -> dict:
    full_hz = np.sqrt(np.clip(eigh(model["stiffness"], model["mass"], eigvals_only=True), 0.0, None)) / (2.0 * np.pi)
    red_hz = np.sqrt(np.clip(eigh(reduced["stiffness"], reduced["mass"], eigvals_only=True), 0.0, None)) / (2.0 * np.pi)
    full_flex = full_hz[(full_hz > 1.0) & (full_hz < cutoff_hz)]
    red_flex = red_hz[(red_hz > 1.0) & (red_hz < cutoff_hz)]
    count = min(full_flex.size, red_flex.size)
    error = np.abs(red_flex[:count] - full_flex[:count]) / full_flex[:count]
    return {
        "cutoff_hz": cutoff_hz,
        "compared_modes": int(count),
        "max_frequency_error": float(np.max(error)) if count else None,
        "full_frequencies_hz": full_flex[:count].tolist(),
        "reduced_frequencies_hz": red_flex[:count].tolist(),
    }


def load_point_check(model: dict, reduced: dict, load_point: dict, freq_hz: np.ndarray) -> dict:
    physical = np.zeros(model["displacement_otm"].shape[0])
    physical[load_point["recovery_row"]] = 1.0
    force_cb = model["displacement_otm"].T @ physical
    force_red = reduced["transform"].T @ force_cb
    row = load_point["recovery_row"]
    u_cb = []
    u_red = []
    b_cb = []
    b_red = []
    f_cb = []
    f_red = []
    for freq in freq_hz:
        omega = 2.0 * np.pi * float(freq)
        q_cb = _solve(model["mass"], model["stiffness"], force_cb, omega)
        q_red = _solve(reduced["mass"], reduced["stiffness"], force_red, omega)
        q_expanded = reduced["transform"] @ q_red
        accel_cb = -(omega**2) * q_cb
        accel_red = -(omega**2) * q_expanded
        u_cb.append(model["displacement_otm"][row] @ q_cb)
        u_red.append(model["displacement_otm"][row] @ q_expanded)
        b_cb.append(q_cb[: model["n_bset"]])
        b_red.append(q_expanded[: model["n_bset"]])
        f_cb.append(model["force_ltm_a"] @ accel_cb + model["force_ltm_d"] @ q_cb)
        f_red.append(model["force_ltm_a"] @ accel_red + model["force_ltm_d"] @ q_expanded)
    u_cb = np.asarray(u_cb)
    u_red = np.asarray(u_red)
    b_cb = np.asarray(b_cb)
    b_red = np.asarray(b_red)
    f_cb = np.asarray(f_cb)
    f_red = np.asarray(f_red)
    df = float(freq_hz[1] - freq_hz[0])

    def rms(values: np.ndarray) -> float:
        return float(np.sqrt(np.sum(np.abs(values) ** 2) * df))

    net_cb = np.sum(f_cb[:, 2::6], axis=1)
    net_red = np.sum(f_red[:, 2::6], axis=1)
    return {
        "load_point": {k: load_point[k] for k in ("name", "grid", "component", "where")},
        "displacement_frf_rms_error": float(np.linalg.norm(u_red - u_cb) / np.linalg.norm(u_cb)),
        "bset_displacement_frf_rms_error": float(np.linalg.norm(b_red - b_cb) / np.linalg.norm(b_cb)),
        "interface_force_frf_rms_error": float(np.linalg.norm(f_red - f_cb) / np.linalg.norm(f_cb)),
        "broadband": {
            "input": "flat force power spectral density of 1 over the sweep band, structural damping 0.02",
            "displacement_rms_error": abs(rms(u_red) - rms(u_cb)) / rms(u_cb),
            "interface_force_rms_error": abs(rms(f_red) - rms(f_cb)) / rms(f_cb),
            "net_vertical_force_rms_error": abs(rms(net_red) - rms(net_cb)) / rms(net_cb),
        },
    }


def check_count(model: dict, n_keep: int, cutoff_hz: float, freq_hz: np.ndarray) -> dict:
    reduced = reduce_delivery(model, characteristic_basis(model, n_keep))
    return {
        "interface_modes": n_keep,
        "reduced_dof": model["n_qset"] + n_keep,
        "frequency": frequency_check(model, reduced, cutoff_hz),
        "cases": [load_point_check(model, reduced, point, freq_hz) for point in model["identity"]["load_points"]],
    }


def main() -> None:
    model = load_delivery()
    identity = model["identity"]
    full_hz = np.sqrt(np.clip(eigh(model["stiffness"], model["mass"], eigvals_only=True), 0.0, None)) / (2.0 * np.pi)
    flexible = full_hz[full_hz > 1.0]
    cutoff_hz = 150.0
    freq_hz = np.linspace(0.7 * float(flexible[0]), cutoff_hz, 80)
    displacement = check_count(model, DISPLACEMENT_MODES, cutoff_hz, freq_hz)
    force = check_count(model, FORCE_MODES, cutoff_hz, freq_hz)
    result = {
        "delivery": "NASA ShockSat1 Craig-Bampton model from MYSTRAN L-set matrices",
        "a_set_order": identity["a_set_order"],
        "bset_count": model["n_bset"],
        "qset_count": model["n_qset"],
        "bset_grids": len(identity["bset_grids"]),
        "qset_first": identity["qset"][0],
        "qset_last": identity["qset"][-1],
        "load_points": [
            {k: point[k] for k in ("name", "grid", "component", "where")} for point in identity["load_points"]
        ],
        "craig_bampton_dof": model["n_bset"] + model["n_qset"],
        "full_model_frequency_error": identity["max_frequency_error"],
        "full_model_min_bset_mac": identity["min_bset_mac"],
        "band_hz": [float(freq_hz[0]), float(freq_hz[-1])],
        "displacement_reduction": displacement,
        "force_reduction": force,
        "note": (
            "24 interface modes hold the frequency and displacement gates. "
            "A force applied on the B-set needs 1016 interface modes before the local interface-force FRF error falls under 1 percent. "
            "Net vertical interface force is already accurate with 24 modes."
        ),
    }
    OUT.write_text(json.dumps(result, indent=2))
    summary = {
        "craig_bampton_dof": result["craig_bampton_dof"],
        "full_model_frequency_error": result["full_model_frequency_error"],
        "displacement_modes": DISPLACEMENT_MODES,
        "displacement_frequency_error": displacement["frequency"]["max_frequency_error"],
        "displacement_cases": [
            {
                "load": case["load_point"]["name"],
                "displacement_frf_rms_error": case["displacement_frf_rms_error"],
                "interface_force_frf_rms_error": case["interface_force_frf_rms_error"],
                "net_vertical_force_rms_error": case["broadband"]["net_vertical_force_rms_error"],
            }
            for case in displacement["cases"]
        ],
        "force_modes": FORCE_MODES,
        "force_cases": [
            {
                "load": case["load_point"]["name"],
                "displacement_frf_rms_error": case["displacement_frf_rms_error"],
                "interface_force_frf_rms_error": case["interface_force_frf_rms_error"],
            }
            for case in force["cases"]
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
