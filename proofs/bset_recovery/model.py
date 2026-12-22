"""Plane-stress plate assembly used by the B-set recovery proof."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class PlateModel:
    """Two plates in series, clamped at x = 0, sharing a vertical interface."""

    xy: np.ndarray
    quads: np.ndarray
    free: np.ndarray
    interface_nodes: np.ndarray
    tip_dof: int
    plate1_nodes: np.ndarray
    plate2_nodes: np.ndarray
    stiffness: sparse.csr_matrix
    mass: sparse.csr_matrix
    ndof_full: int


def _q4_ke_me(xy: np.ndarray, young: float, poisson: float, density: float, thickness: float):
    """Consistent stiffness and mass for one 4-node plane-stress quad."""
    d = young / (1.0 - poisson**2) * np.array(
        [[1.0, poisson, 0.0], [poisson, 1.0, 0.0], [0.0, 0.0, (1.0 - poisson) / 2.0]]
    )
    gauss = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    ke = np.zeros((8, 8))
    me = np.zeros((8, 8))
    for xi in gauss:
        for eta in gauss:
            dndxi = 0.25 * np.array([-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)])
            dndeta = 0.25 * np.array([-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)])
            jac = np.array(
                [
                    [dndxi @ xy[:, 0], dndxi @ xy[:, 1]],
                    [dndeta @ xy[:, 0], dndeta @ xy[:, 1]],
                ]
            )
            det = float(np.linalg.det(jac))
            inv = np.linalg.inv(jac)
            dndx = inv[0, 0] * dndxi + inv[0, 1] * dndeta
            dndy = inv[1, 0] * dndxi + inv[1, 1] * dndeta
            b = np.zeros((3, 8))
            n = np.zeros((2, 8))
            shape = 0.25 * np.array(
                [(1.0 - xi) * (1.0 - eta), (1.0 + xi) * (1.0 - eta), (1.0 + xi) * (1.0 + eta), (1.0 - xi) * (1.0 + eta)]
            )
            for i in range(4):
                b[0, 2 * i] = dndx[i]
                b[1, 2 * i + 1] = dndy[i]
                b[2, 2 * i] = dndy[i]
                b[2, 2 * i + 1] = dndx[i]
                n[0, 2 * i] = shape[i]
                n[1, 2 * i + 1] = shape[i]
            ke += (b.T @ d @ b) * det * thickness
            me += (n.T @ n) * det * thickness * density
    return ke, me


def build_two_plate_model(
    *,
    length: float = 0.60,
    height: float = 0.24,
    thickness: float = 0.006,
    nx_half: int = 24,
    ny: int = 16,
    young: float = 70.0e9,
    poisson: float = 0.33,
    density: float = 2700.0,
) -> PlateModel:
    """Build the assembled free-DOF model and the shared interface."""
    nx = 2 * nx_half
    xs = np.linspace(0.0, length, nx + 1)
    ys = np.linspace(0.0, height, ny + 1)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    xy = np.column_stack([xx.ravel(), yy.ravel()])
    nnode = xy.shape[0]

    def nid(ix: int, iy: int) -> int:
        return iy * (nx + 1) + ix

    quads = []
    for iy in range(ny):
        for ix in range(nx):
            quads.append([nid(ix, iy), nid(ix + 1, iy), nid(ix + 1, iy + 1), nid(ix, iy + 1)])
    quads = np.asarray(quads, dtype=int)

    ndof = 2 * nnode
    rows: list[int] = []
    cols: list[int] = []
    kvals: list[float] = []
    mvals: list[float] = []
    for quad in quads:
        ke, me = _q4_ke_me(xy[quad], young, poisson, density, thickness)
        dofs = np.empty(8, dtype=int)
        dofs[0::2] = 2 * quad
        dofs[1::2] = 2 * quad + 1
        for a in range(8):
            for b in range(8):
                rows.append(int(dofs[a]))
                cols.append(int(dofs[b]))
                kvals.append(float(ke[a, b]))
                mvals.append(float(me[a, b]))
    stiffness = sparse.coo_matrix((kvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    mass = sparse.coo_matrix((mvals, (rows, cols)), shape=(ndof, ndof)).tocsr()

    clamped = [nid(0, iy) for iy in range(ny + 1)]
    fixed = np.array([2 * n for n in clamped] + [2 * n + 1 for n in clamped], dtype=int)
    free_mask = np.ones(ndof, dtype=bool)
    free_mask[fixed] = False
    free = np.nonzero(free_mask)[0]

    interface_nodes = np.array([nid(nx_half, iy) for iy in range(ny + 1)], dtype=int)
    plate1_nodes = np.array([nid(ix, iy) for iy in range(ny + 1) for ix in range(nx_half + 1)], dtype=int)
    plate2_nodes = np.array([nid(ix, iy) for iy in range(ny + 1) for ix in range(nx_half, nx + 1)], dtype=int)
    tip_node = nid(nx, ny // 2)
    tip_dof_full = 2 * tip_node + 1
    tip_matches = np.nonzero(free == tip_dof_full)[0]
    if tip_matches.size != 1:
        raise RuntimeError("tip degree of freedom is not free")

    return PlateModel(
        xy=xy,
        quads=quads,
        free=free,
        interface_nodes=interface_nodes,
        tip_dof=int(tip_matches[0]),
        plate1_nodes=plate1_nodes,
        plate2_nodes=plate2_nodes,
        stiffness=stiffness[free][:, free],
        mass=mass[free][:, free],
        ndof_full=int(free.size),
    )


def free_dof_index(model: PlateModel, node: int, component: int) -> int:
    """Map a full-model node component onto the free-DOF numbering."""
    full = 2 * node + component
    matches = np.nonzero(model.free == full)[0]
    if matches.size != 1:
        raise KeyError(f"node {node} component {component} is fixed or missing")
    return int(matches[0])
