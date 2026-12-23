"""Expand a reduced B-set and recover physical displacement and force."""

from __future__ import annotations

import numpy as np

from modeset.delivery import Delivery, LoadPoint
from modeset.reduce import ReducedModel


def expand_bset(reduced: ReducedModel, q_red: np.ndarray) -> np.ndarray:
    """Expand reduced coordinates to the delivered Craig-Bampton coordinates."""
    q_red = np.asarray(q_red)
    return reduced.transform @ q_red


def recover_bset_displacement(delivery: Delivery, q_cb: np.ndarray) -> np.ndarray:
    """Physical B-set displacement from Craig-Bampton coordinates."""
    q_cb = np.asarray(q_cb)
    return q_cb[delivery.bset_indices]


def recover_displacement(delivery: Delivery, q_cb: np.ndarray) -> np.ndarray:
    """Physical displacement from the output transformation, or the B-set itself."""
    q_cb = np.asarray(q_cb)
    if delivery.displacement_otm is not None:
        return delivery.displacement_otm @ q_cb
    return recover_bset_displacement(delivery, q_cb)


def recover_force(
    delivery: Delivery,
    q_cb: np.ndarray,
    q_cb_ddot: np.ndarray | None = None,
) -> np.ndarray:
    """Physical interface force from the delivered load transformation.

    Prefer the acceleration form ``f = L_a q_ddot + L_d q``. A displacement-form
    load transformation is used when that is what the delivery provides. The
    generalized force on the reduced interface modes is not this physical force.
    """
    q_cb = np.asarray(q_cb)
    if delivery.force_ltm_a is not None and delivery.force_ltm_d is not None:
        if q_cb_ddot is None:
            raise ValueError("acceleration-form force recovery needs Craig-Bampton accelerations")
        return delivery.force_ltm_a @ np.asarray(q_cb_ddot) + delivery.force_ltm_d @ q_cb
    if delivery.force_ltm is not None:
        return delivery.force_ltm @ q_cb
    raise ValueError("delivery has no load transformation for force recovery")


def _recovery_row(delivery: Delivery, point: LoadPoint) -> int | None:
    if point.recovery_row is not None:
        return int(point.recovery_row)
    return delivery.recovery_lookup().get((point.grid, point.component))


def project_load_point(
    delivery: Delivery,
    point: LoadPoint,
    reduced: ReducedModel | None = None,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Project a physical load-point force onto Craig-Bampton or reduced coordinates.

    The force is applied at the named grid and component. An omitted interior
    degree of freedom stays omitted: the load is projected through the output
    transformation, and the solve set does not grow.
    """
    physical_force_cb = np.zeros(delivery.ndof, dtype=float)
    row = _recovery_row(delivery, point)
    if delivery.displacement_otm is not None and row is not None:
        physical = np.zeros(delivery.displacement_otm.shape[0], dtype=float)
        physical[row] = amplitude
        physical_force_cb = delivery.displacement_otm.T @ physical
    else:
        bset_index = delivery.bset_lookup().get((point.grid, point.component))
        if bset_index is None:
            raise ValueError(
                f"load point grid {point.grid} component {point.component} "
                "is not on the B-set and has no output-transformation row"
            )
        physical_force_cb[delivery.bset_indices[bset_index]] = amplitude
    if reduced is None:
        return physical_force_cb
    return reduced.transform.T @ physical_force_cb


def recover_load_point_displacement(
    delivery: Delivery,
    point: LoadPoint,
    q_cb: np.ndarray,
) -> complex | float:
    """Displacement at one load-point grid and component."""
    row = _recovery_row(delivery, point)
    if delivery.displacement_otm is not None and row is not None:
        return (delivery.displacement_otm @ np.asarray(q_cb))[row]
    bset_index = delivery.bset_lookup().get((point.grid, point.component))
    if bset_index is None:
        raise ValueError(
            f"load point grid {point.grid} component {point.component} cannot be recovered"
        )
    return recover_bset_displacement(delivery, q_cb)[bset_index]
