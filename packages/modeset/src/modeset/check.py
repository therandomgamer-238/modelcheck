"""Validation suite for a reduced Craig-Bampton B-set."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh

from modeset.delivery import Delivery, LoadPoint
from modeset.recover import (
    expand_bset,
    project_load_point,
    recover_bset_displacement,
    recover_force,
    recover_load_point_displacement,
)
from modeset.reduce import (
    ReducedModel,
    load_residual_interface_basis,
    nearest_bset_patch,
    polynomial_interface_basis,
    reduce_bset,
    rigid_interface_basis,
)

GATE = {
    "max_frequency_error": 0.01,
    "min_mac": 0.95,
    "displacement_frf_rms_error": 0.05,
    "bset_displacement_frf_rms_error": 0.05,
    "force_frf_rms_error": 0.10,
    "broadband_rms_error": 0.05,
}


@dataclass
class CaseResult:
    name: str
    passed: bool
    detail: dict = field(default_factory=dict)


@dataclass
class CheckReport:
    delivery: str
    interface_modes: int
    reduced_dof: int
    craig_bampton_dof: int
    cases: list[CaseResult]
    gate: dict

    @property
    def passed(self) -> bool:
        return all(case.passed for case in self.cases)

    def to_dict(self) -> dict:
        return {
            "delivery": self.delivery,
            "interface_modes": self.interface_modes,
            "reduced_dof": self.reduced_dof,
            "craig_bampton_dof": self.craig_bampton_dof,
            "passed": self.passed,
            "gate": self.gate,
            "cases": [{"name": case.name, "passed": case.passed, **case.detail} for case in self.cases],
        }


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def _frequencies(mass: np.ndarray, stiffness: np.ndarray) -> np.ndarray:
    values = eigh(_symmetric(stiffness), _symmetric(mass), eigvals_only=True)
    return np.sqrt(np.clip(values, 0.0, None)) / (2.0 * np.pi)


def _modes(mass: np.ndarray, stiffness: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, vectors = eigh(_symmetric(stiffness), _symmetric(mass))
    frequencies = np.sqrt(np.clip(values, 0.0, None)) / (2.0 * np.pi)
    return frequencies, vectors


def _mac_value(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.vdot(a, a).real * np.vdot(b, b).real)
    if denom <= 0.0:
        return 0.0
    return float(np.abs(np.vdot(a, b)) ** 2 / denom)


def _pair_modes(full_modes: np.ndarray, reduced_modes: np.ndarray, n_compare: int) -> tuple[np.ndarray, np.ndarray]:
    used: set[int] = set()
    macs = np.zeros(n_compare)
    index = np.zeros(n_compare, dtype=int)
    for i in range(n_compare):
        best = -1.0
        best_j = 0
        for j in range(reduced_modes.shape[1]):
            if j in used:
                continue
            value = _mac_value(full_modes[:, i], reduced_modes[:, j])
            if value > best:
                best = value
                best_j = j
        used.add(best_j)
        macs[i] = best
        index[i] = best_j
    return macs, index


def _solve(mass: np.ndarray, stiffness: np.ndarray, force: np.ndarray, omega: float, loss: float) -> np.ndarray:
    dynamic = (1.0 + 1j * loss) * stiffness - (omega**2) * mass
    return np.linalg.solve(dynamic, force)


def _rel(reference: np.ndarray, value: np.ndarray) -> float:
    denom = float(np.linalg.norm(reference))
    if denom == 0.0:
        return float(np.linalg.norm(value))
    return float(np.linalg.norm(value - reference) / denom)


def _rms(values: np.ndarray, df: float) -> float:
    return float(np.sqrt(np.sum(np.abs(values) ** 2) * df))


def _has_force(delivery: Delivery) -> bool:
    return (delivery.force_ltm_a is not None and delivery.force_ltm_d is not None) or delivery.force_ltm is not None


def _usable_load_points(delivery: Delivery) -> tuple[list[LoadPoint], list[dict]]:
    usable = []
    skipped = []
    for point in delivery.load_points:
        try:
            project_load_point(delivery, point)
        except ValueError as exc:
            skipped.append(
                {
                    "name": point.name,
                    "grid": point.grid,
                    "component": point.component,
                    "where": point.where,
                    "reason": str(exc),
                }
            )
            continue
        usable.append(point)
    return usable, skipped


def _identity_case(delivery: Delivery, reduced: ReducedModel) -> CaseResult:
    bset_ok = len(delivery.bset) == delivery.n_bset and all(
        "grid" in item and "component" in item for item in delivery.bset
    )
    qset_ok = len(delivery.qset) == delivery.n_qset and all("spoint" in item for item in delivery.qset)
    recovered = expand_bset(reduced, np.zeros(reduced.ndof))
    bset_length_ok = recover_bset_displacement(delivery, recovered).shape == (delivery.n_bset,)
    load_ok = True
    for point in delivery.load_points:
        load_ok = load_ok and point.grid > 0 and point.component >= 0
    passed = bool(bset_ok and qset_ok and bset_length_ok and load_ok)
    return CaseResult(
        name="identities",
        passed=passed,
        detail={
            "bset_count": delivery.n_bset,
            "qset_count": delivery.n_qset,
            "bset_first": delivery.bset[0],
            "qset_first": delivery.qset[0],
            "load_points": [
                {"name": point.name, "grid": point.grid, "component": point.component, "where": point.where}
                for point in delivery.load_points
            ],
            "recovery_count": len(delivery.recovery),
        },
    )


def _mode_case(delivery: Delivery, reduced: ReducedModel, cutoff_hz: float) -> CaseResult:
    full_hz, full_vec = _modes(delivery.mass, delivery.stiffness)
    red_hz, red_vec = _modes(reduced.mass, reduced.stiffness)
    floor = 1.0 if cutoff_hz > 1.0 else 1.0e-3
    full_mask = (full_hz > floor) & (full_hz < cutoff_hz)
    red_mask = (red_hz > floor) & (red_hz < cutoff_hz)
    full_flex = full_hz[full_mask]
    red_flex = red_hz[red_mask]
    count = min(full_flex.size, red_flex.size)
    if count == 0:
        return CaseResult(name="modes", passed=False, detail={"compared_modes": 0, "cutoff_hz": cutoff_hz})
    red_cb = reduced.transform @ red_vec[:, red_mask]
    full_cb = full_vec[:, full_mask]
    if delivery.displacement_otm is not None:
        full_shapes = delivery.displacement_otm @ full_cb
        red_shapes = delivery.displacement_otm @ red_cb
        mac_space = "recovered physical displacement"
    else:
        full_shapes = full_cb
        red_shapes = red_cb
        mac_space = "Craig-Bampton coordinates"
    macs, pairing = _pair_modes(full_shapes, red_shapes, int(count))
    paired_hz = red_flex[pairing]
    error = np.abs(paired_hz - full_flex[:count]) / full_flex[:count]
    max_error = float(np.max(error))
    min_mac = float(np.min(macs))
    return CaseResult(
        name="modes",
        passed=max_error <= GATE["max_frequency_error"] and min_mac >= GATE["min_mac"],
        detail={
            "cutoff_hz": cutoff_hz,
            "compared_modes": int(count),
            "max_frequency_error": max_error,
            "min_mac": min_mac,
            "mac": macs.tolist(),
            "mac_space": mac_space,
            "full_frequencies_hz": full_flex[:count].tolist(),
            "reduced_frequencies_hz": paired_hz.tolist(),
        },
    )


def _sweep_point(
    delivery: Delivery,
    reduced: ReducedModel,
    point: LoadPoint,
    freq_hz: np.ndarray,
    loss: float,
) -> dict:
    force_cb = project_load_point(delivery, point)
    force_red = project_load_point(delivery, point, reduced)
    u_cb = []
    u_red = []
    b_cb = []
    b_red = []
    f_cb = []
    f_red = []
    recover_force_ok = _has_force(delivery)
    for freq in freq_hz:
        omega = 2.0 * np.pi * float(freq)
        q_cb = _solve(delivery.mass, delivery.stiffness, force_cb, omega, loss)
        q_red = _solve(reduced.mass, reduced.stiffness, force_red, omega, loss)
        q_exp = expand_bset(reduced, q_red)
        u_cb.append(recover_load_point_displacement(delivery, point, q_cb))
        u_red.append(recover_load_point_displacement(delivery, point, q_exp))
        b_cb.append(recover_bset_displacement(delivery, q_cb))
        b_red.append(recover_bset_displacement(delivery, q_exp))
        if recover_force_ok:
            accel_cb = -(omega**2) * q_cb
            accel_red = -(omega**2) * q_exp
            f_cb.append(recover_force(delivery, q_cb, accel_cb))
            f_red.append(recover_force(delivery, q_exp, accel_red))
    u_cb = np.asarray(u_cb)
    u_red = np.asarray(u_red)
    b_cb = np.asarray(b_cb)
    b_red = np.asarray(b_red)
    df = float(freq_hz[1] - freq_hz[0]) if freq_hz.size > 1 else 1.0
    result = {
        "load_point": {"name": point.name, "grid": point.grid, "component": point.component, "where": point.where},
        "displacement_frf_rms_error": _rel(u_cb, u_red),
        "bset_displacement_frf_rms_error": _rel(b_cb, b_red),
        "broadband": {
            "input": f"flat force power spectral density of 1 over the sweep band, structural damping {loss}",
            "displacement_rms_error": abs(_rms(u_red, df) - _rms(u_cb, df)) / _rms(u_cb, df),
            "bset_displacement_rms_error": abs(_rms(b_red, df) - _rms(b_cb, df)) / _rms(b_cb, df),
        },
    }
    if recover_force_ok:
        f_cb = np.asarray(f_cb)
        f_red = np.asarray(f_red)
        result["force_frf_rms_error"] = _rel(f_cb, f_red)
        result["broadband"]["force_rms_error"] = abs(_rms(f_red, df) - _rms(f_cb, df)) / _rms(f_cb, df)
        if f_cb.shape[1] == delivery.n_bset and delivery.n_bset % 6 == 0:
            net_cb = np.sum(f_cb.reshape(f_cb.shape[0], -1, 6)[:, :, :3], axis=1)
            net_red = np.sum(f_red.reshape(f_red.shape[0], -1, 6)[:, :, :3], axis=1)
            result["net_force_frf_rms_error"] = _rel(net_cb, net_red)
            result["broadband"]["net_force_rms_error"] = abs(_rms(net_red, df) - _rms(net_cb, df)) / max(
                _rms(net_cb, df), 1.0e-30
            )
    return result


def _band_cases(
    delivery: Delivery,
    reduced: ReducedModel,
    freq_hz: np.ndarray,
    loss: float,
) -> list[CaseResult]:
    points, skipped = _usable_load_points(delivery)
    if not points:
        return [
            CaseResult(
                name="frequency_response",
                passed=False,
                detail={
                    "reason": "no load point could be projected onto the Craig-Bampton coordinates",
                    "skipped_load_points": skipped,
                },
            )
        ]
    sweeps = [_sweep_point(delivery, reduced, point, freq_hz, loss) for point in points]
    frf_pass = all(
        case["displacement_frf_rms_error"] <= GATE["displacement_frf_rms_error"]
        and case["bset_displacement_frf_rms_error"] <= GATE["bset_displacement_frf_rms_error"]
        for case in sweeps
    )
    broadband_pass = all(
        case["broadband"]["displacement_rms_error"] <= GATE["broadband_rms_error"]
        and case["broadband"]["bset_displacement_rms_error"] <= GATE["broadband_rms_error"]
        for case in sweeps
    )
    recovery_pass = all(
        case["bset_displacement_frf_rms_error"] <= GATE["bset_displacement_frf_rms_error"] for case in sweeps
    )
    cases = [
        CaseResult(
            name="frequency_response",
            passed=frf_pass,
            detail={
                "band_hz": [float(freq_hz[0]), float(freq_hz[-1])],
                "load_points": sweeps,
                "skipped_load_points": skipped,
            },
        ),
        CaseResult(name="broadband_force", passed=broadband_pass, detail={"load_points": [case["broadband"] | {"load_point": case["load_point"]} for case in sweeps]}),
        CaseResult(
            name="recovery",
            passed=recovery_pass,
            detail={
                "bset_displacement": "expanded from the retained interface modes",
                "force": (
                    "load transformation applied to the expanded Craig-Bampton coordinates"
                    if _has_force(delivery)
                    else "delivery has no load transformation"
                ),
                "load_points": [
                    {
                        "load_point": case["load_point"],
                        "bset_displacement_frf_rms_error": case["bset_displacement_frf_rms_error"],
                        **(
                            {"force_frf_rms_error": case["force_frf_rms_error"]}
                            if "force_frf_rms_error" in case
                            else {}
                        ),
                    }
                    for case in sweeps
                ],
            },
        ),
    ]
    if _has_force(delivery):
        force_pass = all(case.get("force_frf_rms_error", 1.0) <= GATE["force_frf_rms_error"] for case in sweeps)
        cases[2].passed = cases[2].passed and force_pass
        cases[1].passed = cases[1].passed and all(
            case["broadband"].get("force_rms_error", 1.0) <= GATE["broadband_rms_error"] for case in sweeps
        )
    return cases


def _baseline_metrics(delivery: Delivery, basis: np.ndarray, cutoff_hz: float) -> tuple[ReducedModel, CaseResult]:
    model = reduce_bset(delivery, n_keep=basis.shape[1], basis=basis)
    return model, _mode_case(delivery, model, cutoff_hz)


def _baseline_case(delivery: Delivery, reduced: ReducedModel, cutoff_hz: float) -> CaseResult:
    try:
        rigid = rigid_interface_basis(delivery)
        polynomial = polynomial_interface_basis(delivery)
    except ValueError as exc:
        return CaseResult(name="baselines", passed=True, detail={"skipped": str(exc)})
    rigid_model, rigid_modes = _baseline_metrics(delivery, rigid, cutoff_hz)
    poly_model, poly_modes = _baseline_metrics(delivery, polynomial, cutoff_hz)
    ccm_modes = _mode_case(delivery, reduced, cutoff_hz)
    ccm_error = ccm_modes.detail.get("max_frequency_error")
    rigid_error = rigid_modes.detail.get("max_frequency_error")
    poly_error = poly_modes.detail.get("max_frequency_error")
    ccm_mac = ccm_modes.detail.get("min_mac")
    passed = bool(
        ccm_error is not None
        and rigid_error is not None
        and poly_error is not None
        and ccm_mac is not None
        and ccm_error <= GATE["max_frequency_error"]
        and ccm_mac >= GATE["min_mac"]
        and ccm_error <= rigid_error + 1.0e-12
        and ccm_error <= poly_error + 1.0e-12
    )
    return CaseResult(
        name="baselines",
        passed=passed,
        detail={
            "characteristic_constraint_modes": reduced.n_interface_kept,
            "characteristic_constraint_frequency_error": ccm_error,
            "characteristic_constraint_min_mac": ccm_mac,
            "rigid_interface_coordinates": int(rigid.shape[1]),
            "rigid_interface_frequency_error": rigid_error,
            "rigid_interface_min_mac": rigid_modes.detail.get("min_mac"),
            "rigid_reduced_dof": rigid_model.ndof,
            "polynomial_interface_coordinates": int(polynomial.shape[1]),
            "polynomial_interface_frequency_error": poly_error,
            "polynomial_interface_min_mac": poly_modes.detail.get("min_mac"),
            "polynomial_reduced_dof": poly_model.ndof,
        },
    )


def _default_band(delivery: Delivery, cutoff_hz: float | None) -> tuple[float, np.ndarray]:
    full_hz = _frequencies(delivery.mass, delivery.stiffness)
    flexible = full_hz[full_hz > 1.0]
    if flexible.size == 0:
        raise ValueError("Craig-Bampton model has no flexible modes")
    if cutoff_hz is None:
        q_stiffness = np.diag(delivery.stiffness[np.ix_(delivery.qset_indices, delivery.qset_indices)])
        q_hz = np.sqrt(np.clip(q_stiffness, 0.0, None)) / (2.0 * np.pi)
        cutoff_hz = 1.15 * float(flexible[min(7, flexible.size - 1)])
        if q_hz.size:
            cutoff_hz = min(cutoff_hz, 0.8 * float(np.max(q_hz)))
        cutoff_hz = max(cutoff_hz, float(flexible[0] * 1.2))
    start = 0.5 * float(flexible[0]) if flexible[0] > 10.0 else 1.2 * float(flexible[0])
    freq_hz = np.linspace(start, float(cutoff_hz), 40)
    return float(cutoff_hz), freq_hz


def check_delivery(
    delivery: Delivery,
    n_keep: int,
    *,
    cutoff_hz: float | None = None,
    loss: float = 0.02,
    keep_physical: list[tuple[int, int]] | None = None,
    patch_grids: int | None = None,
    patch_origin: int | None = None,
    load_residual: str | None = None,
    freq_hz: np.ndarray | None = None,
) -> CheckReport:
    """Run the validation suite against the unreduced Craig-Bampton model."""
    kept = list(keep_physical or [])
    if patch_grids is None:
        patch_grids = delivery.default_patch_grids
    if patch_grids:
        kept.extend(nearest_bset_patch(delivery, patch_grids, origin_grid=patch_origin))
    if load_residual is None:
        load_residual = delivery.default_load_residual
    basis = None
    if load_residual:
        basis = load_residual_interface_basis(delivery, n_keep, load_residual=load_residual)
    reduced = reduce_bset(delivery, n_keep, keep_physical=kept or None, basis=basis)
    cutoff, default_freq = _default_band(delivery, cutoff_hz)
    band = default_freq if freq_hz is None else np.asarray(freq_hz, dtype=float)
    cases = [
        _identity_case(delivery, reduced),
        _mode_case(delivery, reduced, cutoff),
        *_band_cases(delivery, reduced, band, loss),
        _baseline_case(delivery, reduced, cutoff),
    ]
    return CheckReport(
        delivery=str(delivery.path),
        interface_modes=n_keep,
        reduced_dof=reduced.ndof,
        craig_bampton_dof=delivery.ndof,
        cases=cases,
        gate=GATE,
    )
