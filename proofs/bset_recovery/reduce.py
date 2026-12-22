"""Craig-Bampton reduction, interface reduction, and LTM/OTM recovery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, splu

from proofs.bset_recovery.model import PlateModel, free_dof_index


@dataclass
class CraigBampton:
    """Assembled Craig-Bampton model with physical B-set coordinates."""

    mass: np.ndarray
    stiffness: np.ndarray
    transform: np.ndarray
    bset: np.ndarray
    n_modes_1: int
    n_modes_2: int
    interface_full_dofs: np.ndarray
    plate1_force_ltm_a: np.ndarray
    plate1_force_ltm_d: np.ndarray

    @property
    def ndof(self) -> int:
        return int(self.mass.shape[0])

    @property
    def n_interface(self) -> int:
        return int(self.bset.size)


@dataclass
class ReducedInterface:
    """Craig-Bampton model after the physical B-set has been replaced."""

    name: str
    mass: np.ndarray
    stiffness: np.ndarray
    transform: np.ndarray
    interface_basis: np.ndarray
    n_interface_kept: int

    @property
    def ndof(self) -> int:
        return int(self.mass.shape[0])


def _substructure_dofs(model: PlateModel, nodes: np.ndarray) -> np.ndarray:
    dofs = []
    free_lookup = {int(dof): i for i, dof in enumerate(model.free)}
    for node in nodes:
        for component in (0, 1):
            full = 2 * int(node) + component
            if full in free_lookup:
                dofs.append(free_lookup[full])
    return np.asarray(dofs, dtype=int)


def _interface_local(model: PlateModel, sub_dofs: np.ndarray) -> np.ndarray:
    wanted = []
    for node in model.interface_nodes:
        for component in (0, 1):
            wanted.append(free_dof_index(model, int(node), component))
    lookup = {int(dof): i for i, dof in enumerate(sub_dofs)}
    return np.asarray([lookup[dof] for dof in wanted], dtype=int)


def _craig_bampton_component(
    stiffness: sparse.csr_matrix,
    mass: sparse.csr_matrix,
    interface_local: np.ndarray,
    n_modes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ndof = stiffness.shape[0]
    interior = np.setdiff1d(np.arange(ndof), interface_local, assume_unique=False)
    k_ii = stiffness[interior][:, interior].tocsc()
    m_ii = mass[interior][:, interior]
    k_ib = stiffness[interior][:, interface_local]
    lu = splu(k_ii)
    psi = -lu.solve(k_ib.toarray())
    n_keep = min(n_modes, max(interior.size - 2, 1))
    eigenvalues, modes = eigsh(k_ii, k=n_keep, M=m_ii.tocsc(), sigma=0.0, which="LM")
    order = np.argsort(eigenvalues)
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    modes = modes[:, order]
    modal_mass = np.einsum("ik,ij,jk->k", modes, m_ii.toarray(), modes)
    modes = modes / np.sqrt(modal_mass)
    transform = np.zeros((ndof, n_keep + interface_local.size))
    transform[np.ix_(interior, np.arange(n_keep))] = modes
    transform[np.ix_(interior, n_keep + np.arange(interface_local.size))] = psi
    transform[np.ix_(interface_local, n_keep + np.arange(interface_local.size))] = np.eye(interface_local.size)
    mass_cb = transform.T @ mass @ transform
    stiff_cb = transform.T @ stiffness @ transform
    mass_cb = 0.5 * (mass_cb + mass_cb.T)
    stiff_cb = 0.5 * (stiff_cb + stiff_cb.T)
    return mass_cb, stiff_cb, transform


def build_craig_bampton(model: PlateModel, n_modes_each: int) -> CraigBampton:
    """Reduce each plate with Craig-Bampton and assemble on the shared B-set."""
    dofs1 = _substructure_dofs(model, model.plate1_nodes)
    dofs2 = _substructure_dofs(model, model.plate2_nodes)
    iface1 = _interface_local(model, dofs1)
    iface2 = _interface_local(model, dofs2)
    k1 = model.stiffness[dofs1][:, dofs1]
    m1 = model.mass[dofs1][:, dofs1]
    k2 = model.stiffness[dofs2][:, dofs2]
    m2 = model.mass[dofs2][:, dofs2]
    _, _, t1 = _craig_bampton_component(k1, m1, iface1, n_modes_each)
    _, _, t2 = _craig_bampton_component(k2, m2, iface2, n_modes_each)
    # Physical B-set force on plate 1: f_b = M1[b,:] u1_ddot + K1[b,:] u1.
    # With u1 = T1 q1, the LTM is the interface rows of M1 T1 and K1 T1.
    plate1_force_ltm_a = (m1[iface1, :] @ t1).copy()
    plate1_force_ltm_d = (k1[iface1, :] @ t1).copy()

    n1 = t1.shape[1] - iface1.size
    n2 = t2.shape[1] - iface2.size
    n_if = iface1.size
    ndof = n1 + n2 + n_if

    transform = np.zeros((model.ndof_full, ndof))
    transform[np.ix_(dofs1, np.arange(n1))] = t1[:, :n1]
    transform[np.ix_(dofs2, n1 + np.arange(n2))] = t2[:, :n2]
    # Interface columns: both plates carry the same physical B-set motion.
    transform[np.ix_(dofs1, n1 + n2 + np.arange(n_if))] = t1[:, n1:]
    transform[np.ix_(dofs2, n1 + n2 + np.arange(n_if))] += t2[:, n2:]
    # Shared interface rows were written twice. Keep one copy.
    interface_full = np.array(
        [free_dof_index(model, int(node), component) for node in model.interface_nodes for component in (0, 1)],
        dtype=int,
    )
    transform[interface_full, n1 + n2 :] = np.eye(n_if)

    # Project the assembled model. This keeps the shared B-set once and
    # includes the interior constraint-mode coupling from both plates.
    mass = transform.T @ model.mass @ transform
    stiff = transform.T @ model.stiffness @ transform
    mass = 0.5 * (mass + mass.T)
    stiff = 0.5 * (stiff + stiff.T)

    bset = n1 + n2 + np.arange(n_if)
    return CraigBampton(
        mass=mass,
        stiffness=stiff,
        transform=transform,
        bset=bset,
        n_modes_1=n1,
        n_modes_2=n2,
        interface_full_dofs=interface_full,
        plate1_force_ltm_a=plate1_force_ltm_a,
        plate1_force_ltm_d=plate1_force_ltm_d,
    )


def _reduce_interface(cb: CraigBampton, basis: np.ndarray, name: str) -> ReducedInterface:
    n_modal = cb.ndof - cb.n_interface
    n_keep = basis.shape[1]
    transform_if = np.zeros((cb.ndof, n_modal + n_keep))
    transform_if[:n_modal, :n_modal] = np.eye(n_modal)
    transform_if[cb.bset, n_modal:] = basis
    mass = transform_if.T @ cb.mass @ transform_if
    stiff = transform_if.T @ cb.stiffness @ transform_if
    return ReducedInterface(
        name=name,
        mass=0.5 * (mass + mass.T),
        stiffness=0.5 * (stiff + stiff.T),
        transform=cb.transform @ transform_if,
        interface_basis=basis,
        n_interface_kept=n_keep,
    )


def characteristic_constraint_basis(cb: CraigBampton, n_keep: int) -> np.ndarray:
    """System-level characteristic constraint modes of the assembled B-set."""
    b = cb.bset
    mass_bb = cb.mass[np.ix_(b, b)]
    stiff_bb = cb.stiffness[np.ix_(b, b)]
    _, modes = eigh(stiff_bb, mass_bb)
    n_keep = min(n_keep, modes.shape[1])
    return modes[:, :n_keep]


def rigid_interface_basis(model: PlateModel) -> np.ndarray:
    """Three rigid motions of the interface: two translations and one rotation."""
    nodes = model.interface_nodes
    xy = model.xy[nodes]
    center = xy.mean(axis=0)
    basis = np.zeros((2 * nodes.size, 3))
    for i, (x, y) in enumerate(xy):
        basis[2 * i, 0] = 1.0
        basis[2 * i + 1, 1] = 1.0
        basis[2 * i, 2] = -(y - center[1])
        basis[2 * i + 1, 2] = x - center[0]
    q, _ = np.linalg.qr(basis)
    return q


def polynomial_interface_basis(model: PlateModel) -> np.ndarray:
    """Rigid interface plus first-order stretch, shear, and bending fields."""
    nodes = model.interface_nodes
    xy = model.xy[nodes]
    center = xy.mean(axis=0)
    y = xy[:, 1] - center[1]
    scale = np.max(np.abs(y)) or 1.0
    yn = y / scale
    rigid = rigid_interface_basis(model)
    extra = np.zeros((2 * nodes.size, 4))
    for i, eta in enumerate(yn):
        extra[2 * i, 0] = eta  # stretch along the interface
        extra[2 * i + 1, 1] = eta  # shear
        extra[2 * i, 2] = eta * eta  # quadratic opening
        extra[2 * i + 1, 3] = eta * eta
    # Remove the rigid part so the added fields stay independent.
    extra = extra - rigid @ (rigid.T @ extra)
    q_extra, r = np.linalg.qr(extra)
    keep = np.abs(np.diag(r)) > 1.0e-10
    return np.column_stack([rigid, q_extra[:, keep]])


def reduce_with_basis(cb: CraigBampton, basis: np.ndarray, name: str) -> ReducedInterface:
    return _reduce_interface(cb, basis, name)


def modal_solution(mass: np.ndarray, stiffness: np.ndarray, n_modes: int) -> tuple[np.ndarray, np.ndarray]:
    n_modes = min(n_modes, mass.shape[0] - 1)
    eigenvalues, modes = eigh(stiffness, mass, subset_by_index=(0, n_modes - 1))
    frequencies = np.sqrt(np.maximum(eigenvalues, 0.0)) / (2.0 * np.pi)
    return frequencies, modes


def sparse_modal_solution(
    mass: sparse.csr_matrix, stiffness: sparse.csr_matrix, n_modes: int
) -> tuple[np.ndarray, np.ndarray]:
    eigenvalues, modes = eigsh(stiffness.tocsc(), k=n_modes, M=mass.tocsc(), sigma=0.0, which="LM")
    order = np.argsort(eigenvalues)
    frequencies = np.sqrt(np.maximum(eigenvalues[order], 0.0)) / (2.0 * np.pi)
    return frequencies, modes[:, order]


def mac_value(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.vdot(a, a).real * np.vdot(b, b).real)
    if denom <= 0.0:
        return 0.0
    return float(np.abs(np.vdot(a, b)) ** 2 / denom)


def pair_modes(full_modes: np.ndarray, reduced_modes: np.ndarray, n_compare: int) -> tuple[np.ndarray, np.ndarray]:
    """Pair each full mode with the unused reduced mode of highest MAC."""
    used = set()
    macs = np.zeros(n_compare)
    index = np.zeros(n_compare, dtype=int)
    for i in range(n_compare):
        best = -1.0
        best_j = 0
        for j in range(reduced_modes.shape[1]):
            if j in used:
                continue
            value = mac_value(full_modes[:, i], reduced_modes[:, j])
            if value > best:
                best = value
                best_j = j
        used.add(best_j)
        macs[i] = best
        index[i] = best_j
    return macs, index


def interface_force_ltm(cb: CraigBampton) -> tuple[np.ndarray, np.ndarray]:
    """Acceleration and displacement LTMs from plate-1 Craig-Bampton coordinates to B-set force.

    The assembled B-set residual is the external interface load. The force
    carried across the cut is the plate-1 B-set residual,
    f_b = M1_b,: q1_ddot + K1_b,: q1,
    with q1 = [plate-1 modes, physical B-set].
    """
    return cb.plate1_force_ltm_a.copy(), cb.plate1_force_ltm_d.copy()


def plate1_coordinates(cb: CraigBampton, q: np.ndarray) -> np.ndarray:
    """Pick plate-1 modal coordinates and the shared physical B-set from the assembly."""
    return np.concatenate([q[: cb.n_modes_1], q[cb.bset]])


def recover_interface_force(
    cb: CraigBampton,
    q: np.ndarray,
    q_ddot: np.ndarray,
) -> np.ndarray:
    """Recover the plate-1 physical B-set force from assembled Craig-Bampton coordinates."""
    ltm_a, ltm_d = interface_force_ltm(cb)
    return ltm_a @ plate1_coordinates(cb, q_ddot) + ltm_d @ plate1_coordinates(cb, q)


def expand_reduced_state(reduced: ReducedInterface, cb: CraigBampton, q_red: np.ndarray) -> np.ndarray:
    """Expand reduced coordinates to Craig-Bampton coordinates, restoring the B-set."""
    n_modal = cb.ndof - cb.n_interface
    q_cb = np.zeros(cb.ndof, dtype=q_red.dtype)
    q_cb[:n_modal] = q_red[:n_modal]
    q_cb[cb.bset] = reduced.interface_basis @ q_red[n_modal:]
    return q_cb


def harmonic_response(mass: np.ndarray, stiffness: np.ndarray, force: np.ndarray, omega: float, damping: float) -> np.ndarray:
    dynamic = stiffness + 1j * damping * omega * mass - (omega**2) * mass
    return np.linalg.solve(dynamic, force)


def net_interface_force(model: PlateModel, nodal_force: np.ndarray) -> np.ndarray:
    """Resultant force and moment of a B-set force vector."""
    nodes = model.interface_nodes
    xy = model.xy[nodes]
    center = xy.mean(axis=0)
    fx = nodal_force[0::2]
    fy = nodal_force[1::2]
    moment = np.sum((xy[:, 0] - center[0]) * fy - (xy[:, 1] - center[1]) * fx)
    return np.array([fx.sum(), fy.sum(), moment])
