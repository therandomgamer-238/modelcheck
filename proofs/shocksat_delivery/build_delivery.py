"""Build a ShockSat Craig-Bampton delivery from MYSTRAN L-set matrices.

MYSTRAN 19 assembled the ShockSat stiffness and mass, then hung while writing
OUTPUT4. The L-set scratch files from that run are the source matrices. This
script keeps the bottom-face B-set, adds fixed-interface modes, and writes the
OP4 plus the grid, B-set, Q-set, and load-point identities.
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
from pyyeti.nastran import op4
from scipy import sparse
from scipy.sparse.linalg import eigsh, splu

ROOT = Path(__file__).resolve().parents[2]
RUN = Path("/tmp/shocksat/run")
OUT_DIR = ROOT / "data" / "craig_bampton_deliveries" / "shocksat"
CACHE = Path("/tmp/shocksat/cb_cache.npz")
NDOF = 399054
N_MODES = 48
BASE_Z_TOL = 0.15
QSET_START = 8000001


def log(message: str) -> None:
    print(message, flush=True)


def nastran_float(field: str) -> float:
    text = field.strip()
    if not text:
        return 0.0
    if "e" in text.lower():
        return float(text)
    for index in range(1, len(text)):
        if text[index] in "+-" and text[index - 1] not in "eE":
            return float(text[:index] + "e" + text[index:])
    return float(text)


def read_mystran_crs(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = path.read_bytes()
    pos = 0

    def record() -> bytes:
        nonlocal pos
        size = struct.unpack_from("<i", data, pos)[0]
        payload = data[pos + 4 : pos + 4 + size]
        end = struct.unpack_from("<i", data, pos + 4 + size)[0]
        if end != size:
            raise ValueError(f"bad Fortran record in {path}")
        pos += 8 + size
        return payload

    record()
    nterm = struct.unpack("<i", record())[0]
    rows = np.empty(nterm, dtype=np.int32)
    cols = np.empty(nterm, dtype=np.int32)
    vals = np.empty(nterm, dtype=np.float64)
    for index in range(nterm):
        row, col, value = struct.unpack("<iid", record())
        rows[index] = row
        cols[index] = col
        vals[index] = value
    return rows, cols, vals


def load_symmetric(path: Path) -> sparse.csr_matrix:
    rows, cols, vals = read_mystran_crs(path)
    matrix = sparse.coo_matrix((vals, (rows - 1, cols - 1)), shape=(NDOF, NDOF)).tocsr()
    return (0.5 * (matrix + matrix.T)).tocsr()


def parse_lset(path: Path) -> dict[tuple[int, int], int]:
    mapping: dict[tuple[int, int], int] = {}
    grid = None
    in_table = False
    for line in path.read_text(errors="replace").splitlines():
        if "DEGREE OF FREEDOM TABLE SORTED ON GRID POINT" in line:
            in_table = True
            continue
        if not in_table:
            continue
        if line.startswith("TOTAL NUMBER OF DOF"):
            break
        parts = line.split()
        if len(parts) < 16:
            continue
        if "-" in parts[0] and parts[0][0].isdigit():
            grid_text, comp_text = parts[0].split("-")
            grid = int(grid_text)
            comp = int(comp_text)
            numbers = parts[2:]
        elif parts[0].startswith("-") and grid is not None:
            comp = int(parts[0][1:])
            numbers = parts[2:]
        else:
            continue
        if len(numbers) < 14:
            continue
        lset = int(numbers[13])
        if lset > 0:
            mapping[(grid, comp)] = lset
    if len(mapping) != NDOF:
        raise ValueError(f"L-set map has {len(mapping)} degrees of freedom, expected {NDOF}")
    return mapping


def parse_grids(path: Path) -> dict[int, tuple[float, float, float]]:
    grids = {}
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("GRID"):
            continue
        padded = line.ljust(48)
        grids[int(padded[8:16])] = (
            nastran_float(padded[24:32]),
            nastran_float(padded[32:40]),
            nastran_float(padded[40:48]),
        )
    return grids


def select_interface(grids: dict[int, tuple[float, float, float]]) -> list[int]:
    zmin = min(z for *_, z in grids.values())
    return sorted(grid for grid, (*_, z) in grids.items() if z <= zmin + BASE_Z_TOL)


def interior_load_grid(grids: dict[int, tuple[float, float, float]], base: set[int]) -> int:
    candidates = [grid for grid in grids if grid not in base]
    return max(candidates, key=lambda grid: grids[grid][2])


def boundary_load_grid(grids: dict[int, tuple[float, float, float]], base: list[int]) -> int:
    xy = np.array([grids[grid][:2] for grid in base])
    center = xy.mean(axis=0)
    offset = np.linalg.norm(xy - center, axis=1)
    return int(base[int(np.argmin(offset))])


def block_left_product(left: np.ndarray, right: sparse.spmatrix, block: int = 20000) -> np.ndarray:
    """Return left.T @ right without densifying the tall sparse factor."""
    product = np.zeros((left.shape[1], right.shape[1]))
    for start in range(0, left.shape[0], block):
        stop = min(start + block, left.shape[0])
        product += left[start:stop].T @ right[start:stop].toarray()
    return product


def sparse_times_columns(matrix: sparse.spmatrix, columns: np.ndarray, block: int = 20000) -> np.ndarray:
    product = np.zeros((matrix.shape[0], columns.shape[1]))
    for start in range(0, columns.shape[0], block):
        stop = min(start + block, columns.shape[0])
        product += matrix[:, start:stop] @ np.asarray(columns[start:stop])
    return product


def block_gram(left: np.ndarray, right: np.ndarray, block: int = 20000) -> np.ndarray:
    product = np.zeros((left.shape[1], right.shape[1]))
    for start in range(0, left.shape[0], block):
        stop = min(start + block, left.shape[0])
        product += np.asarray(left[start:stop]).T @ np.asarray(right[start:stop])
    return product


def mass_normalize(modes: np.ndarray, mass: sparse.spmatrix) -> np.ndarray:
    scaled = np.array(modes, dtype=float, copy=True)
    for column in range(scaled.shape[1]):
        vector = scaled[:, column]
        modal_mass = float(vector @ (mass @ vector))
        if modal_mass <= 0.0:
            raise ValueError("fixed-interface mode has non-positive modal mass")
        scaled[:, column] = vector / np.sqrt(modal_mass)
    return scaled


def build() -> dict:
    started = time.time()
    mapping = parse_lset(RUN / "shocksat_dof.F06")
    grids = parse_grids(RUN / "shocksat_kll.dat")
    base = select_interface(grids)
    base_set = set(base)
    bset_ids = [(grid, component) for grid in base for component in range(1, 7)]
    bset = np.array([mapping[item] - 1 for item in bset_ids], dtype=np.int32)
    interior = np.setdiff1d(np.arange(NDOF, dtype=np.int32), bset)
    interior_lookup = -np.ones(NDOF, dtype=np.int32)
    interior_lookup[interior] = np.arange(interior.size, dtype=np.int32)
    log(f"B-set {bset.size} from {len(base)} grids; interior {interior.size}")

    stiffness = load_symmetric(RUN / "shocksat_kll.L2G")
    mass = load_symmetric(RUN / "shocksat_kll.L2I")
    log(f"loaded matrices in {time.time() - started:.1f}s")

    k_ii = stiffness[interior][:, interior].tocsc()
    m_ii = mass[interior][:, interior].tocsc()
    k_ib = stiffness[interior][:, bset].tocsc()
    m_ib = mass[interior][:, bset].tocsc()
    k_bb = stiffness[bset][:, bset].toarray()
    m_bb = mass[bset][:, bset].toarray()
    k_bi = stiffness[bset][:, interior].tocsr()
    m_bi = mass[bset][:, interior].tocsr()

    factor_started = time.time()
    factor = splu(k_ii)
    log(f"factored fixed-interface stiffness in {time.time() - factor_started:.1f}s")

    mode_started = time.time()
    eigenvalues, modes = eigsh(k_ii, k=N_MODES, M=m_ii, sigma=1.0, which="LM")
    order = np.argsort(eigenvalues)
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    modes = mass_normalize(modes[:, order], m_ii)
    fixed_hz = np.sqrt(eigenvalues) / (2.0 * np.pi)
    log(f"fixed-interface modes in {time.time() - mode_started:.1f}s; highest {fixed_hz[-1]:.2f} Hz")

    n_b = bset.size
    n_q = modes.shape[1]
    mass_qb = np.zeros((n_q, n_b))
    stiff_bb = k_bb.copy()
    load_grid = interior_load_grid(grids, base_set)
    load_dof = mapping[(load_grid, 3)] - 1
    load_interior = int(interior_lookup[load_dof])
    if load_interior < 0:
        raise ValueError("interior load degree of freedom is not in the omitted set")
    psi_load = np.zeros(n_b)
    phi_load = modes[load_interior].copy()

    scratch = Path("/tmp/shocksat")
    scratch.mkdir(parents=True, exist_ok=True)
    psi_columns = np.memmap(scratch / "psi.dat", dtype=np.float64, mode="w+", shape=(interior.size, n_b))
    mass_psi = np.memmap(scratch / "mass_psi.dat", dtype=np.float64, mode="w+", shape=(interior.size, n_b))

    constraint_started = time.time()
    for column in range(n_b):
        rhs = -np.asarray(k_ib[:, column].todense()).ravel()
        psi = factor.solve(rhs)
        if column in (0, n_b - 1):
            residual = np.linalg.norm(k_ii @ psi - rhs) / max(np.linalg.norm(rhs), 1.0)
            log(f"constraint column {column} residual {residual:.3e}")
        applied = m_ii @ psi
        psi_columns[:, column] = psi
        mass_psi[:, column] = applied
        mass_qb[:, column] = modes.T @ (applied + m_ib[:, column].toarray().ravel())
        stiff_bb[:, column] += k_bi @ psi
        psi_load[column] = psi[load_interior]
        if column % 200 == 0:
            psi_columns.flush()
            mass_psi.flush()
            log(f"constraint modes {column}/{n_b} in {time.time() - constraint_started:.1f}s")
    psi_columns.flush()
    mass_psi.flush()
    mass_bb = m_bb + sparse_times_columns(m_bi, psi_columns)
    mass_bb += block_left_product(psi_columns, m_ib)
    mass_bb += block_gram(psi_columns, mass_psi)
    mass_bb = 0.5 * (mass_bb + mass_bb.T)
    stiff_bb = 0.5 * (stiff_bb + stiff_bb.T)
    log(f"constraint modes finished in {time.time() - constraint_started:.1f}s")

    mass_cb = np.zeros((n_b + n_q, n_b + n_q))
    stiff_cb = np.zeros_like(mass_cb)
    mass_cb[:n_b, :n_b] = mass_bb
    mass_cb[:n_b, n_b:] = mass_qb.T
    mass_cb[n_b:, :n_b] = mass_qb
    mass_cb[n_b:, n_b:] = np.eye(n_q)
    stiff_cb[:n_b, :n_b] = stiff_bb
    stiff_cb[n_b:, n_b:] = np.diag(eigenvalues)

    # Interface force LTM: f_b = M[b, :] u_ddot + K[b, :] u, with u = T q.
    force_ltm_a = np.zeros((n_b, n_b + n_q))
    force_ltm_d = np.zeros((n_b, n_b + n_q))
    force_ltm_a[:, :n_b] = m_bb + sparse_times_columns(m_bi, psi_columns)
    force_ltm_a[:, n_b:] = m_bi @ modes
    force_ltm_d[:, :n_b] = k_bb + sparse_times_columns(k_bi, psi_columns)
    force_ltm_d[:, n_b:] = k_bi @ modes

    recovery = []
    mug_rows = []
    for grid, component in bset_ids:
        recovery.append({"grid": grid, "component": component})
        row = np.zeros(n_b + n_q)
        row[bset_ids.index((grid, component))] = 1.0
        mug_rows.append(row)
    recovery.append({"grid": load_grid, "component": 3})
    interior_row = np.zeros(n_b + n_q)
    interior_row[:n_b] = psi_load
    interior_row[n_b:] = phi_load
    mug_rows.append(interior_row)
    mug1 = np.vstack(mug_rows)

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE,
        mass=mass_cb,
        stiffness=stiff_cb,
        mug1=mug1,
        force_ltm_a=force_ltm_a,
        force_ltm_d=force_ltm_d,
        fixed_hz=fixed_hz,
        psi_load=psi_load,
        phi_load=phi_load,
    )
    log(f"cached Craig-Bampton matrices at {CACHE}")

    del factor, k_ii, m_ii, psi_columns, mass_psi
    reference_started = time.time()
    ref_vals, ref_vecs = eigsh(stiffness.tocsc(), k=16, M=mass.tocsc(), sigma=1.0, which="LM")
    ref_order = np.argsort(ref_vals)
    ref_hz = np.sqrt(np.clip(ref_vals[ref_order], 0.0, None)) / (2.0 * np.pi)
    ref_vecs = ref_vecs[:, ref_order]
    log(f"full-model reference modes in {time.time() - reference_started:.1f}s")

    from scipy.linalg import eigh

    cb_vals, cb_vecs = eigh(stiff_cb, mass_cb)
    cb_hz = np.sqrt(np.clip(cb_vals, 0.0, None)) / (2.0 * np.pi)
    ref_flex = ref_hz[ref_hz > 1.0]
    cb_flex = cb_hz[cb_hz > 1.0]
    count = min(ref_flex.size, cb_flex.size, 8)
    freq_error = np.abs(cb_flex[:count] - ref_flex[:count]) / ref_flex[:count]

    macs = []
    ref_flex_vecs = ref_vecs[:, ref_hz > 1.0]
    cb_flex_vecs = cb_vecs[:, cb_hz > 1.0]
    for index in range(count):
        physical = np.zeros(n_b)
        full = np.zeros(n_b)
        for local, dof in enumerate(bset):
            physical[local] = cb_flex_vecs[local, index]
            full[local] = ref_flex_vecs[int(dof), index]
        macs.append(float((physical @ full) ** 2 / ((physical @ physical) * (full @ full))))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    op4.write(
        OUT_DIR / "shocksat.op4",
        ["mxx", "kxx", "mug1", "ltm_a", "ltm_d"],
        [mass_cb, stiff_cb, mug1, force_ltm_a, force_ltm_d],
        binary=True,
        forms=[6, 6, 2, 2, 2],
    )
    identity = {
        "source": "NASA ShockSat1 structural deck, MYSTRAN 19 L-set matrices",
        "source_url": "https://nescacademy.nasa.gov/workshops/ShockSat/ShockSat1",
        "a_set_order": "B-set, then Q-set",
        "units": "inch, consistent with the ShockSat deck",
        "bset_grids": base,
        "bset": [{"grid": grid, "component": component} for grid, component in bset_ids],
        "qset": [{"spoint": QSET_START + mode, "mode": mode + 1} for mode in range(n_q)],
        "fixed_interface_hz": fixed_hz.tolist(),
        "recovery": recovery,
        "load_points": [
            {
                "name": "boundary",
                "grid": boundary_load_grid(grids, base),
                "component": 3,
                "where": "B-set degree of freedom",
            },
            {
                "name": "interior",
                "grid": load_grid,
                "component": 3,
                "where": "omitted interior degree of freedom",
            },
        ],
        "craig_bampton_dof": n_b + n_q,
        "full_model_hz": ref_hz.tolist(),
        "craig_bampton_hz": cb_hz[:12].tolist(),
        "compared_modes": int(count),
        "max_frequency_error": float(np.max(freq_error)),
        "min_bset_mac": float(np.min(macs)),
        "build_seconds": time.time() - started,
    }
    # Recovery row for each load point.
    for point in identity["load_points"]:
        point["recovery_row"] = next(
            index
            for index, item in enumerate(recovery)
            if item["grid"] == point["grid"] and item["component"] == point["component"]
        )
    (OUT_DIR / "identity.json").write_text(json.dumps(identity, indent=2))
    log(json.dumps({k: identity[k] for k in (
        "craig_bampton_dof",
        "compared_modes",
        "max_frequency_error",
        "min_bset_mac",
        "build_seconds",
    )}, indent=2))
    return identity


if __name__ == "__main__":
    build()
