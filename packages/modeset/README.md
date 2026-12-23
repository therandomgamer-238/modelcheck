# modeset

`modeset` reads delivered Craig-Bampton models, reduces the physical B-set with characteristic constraint modes, couples two models on a shared B-set, and recovers physical interface displacement and force.

The solve coordinates can be smaller than the delivered B-set. The reported interface quantities stay physical: B-set displacement from the retained interface modes, and interface force from the delivered load transformation.

Nastran remains the usual way to create the Craig-Bampton delivery. This package starts from that delivery.

The method note is `papers/reducing_the_craig_bampton_bset.tex`. Suite results are in `docs/modeset-suite-results.md`. Delivery license notices are in `docs/delivery-licenses.md`.

## What it does

- **delivery.** Read OP4 mass and stiffness, ASM grids, PCH recovery maps, and identity tables.
- **reduce.** Characteristic constraint modes and the reduced mass and stiffness.
- **recover.** Expand the B-set, apply output and load transformations, and project load-point forces.
- **couple.** Match two deliveries on grid and component, assemble the physical Craig-Bampton model, and reduce both B-sets on one shared interface basis.
- **check.** Identities, modes with MAC, frequency response, broadband force, recovery, and rigid-interface plus polynomial baselines, each with a written pass or fail.
- **check-couple.** Compare the reduced coupled model with the unreduced Craig-Bampton assembly: frequencies, physical B-set displacement, and interface force.

A reduced model writes `tb`, the transformation from reduced coordinates back to Craig-Bampton coordinates, and `phib`, the retained interface modes. Physical B-set displacement is `phib` times the interface-mode amplitudes, with any kept physical B-set degrees of freedom copied through. Interface force is the delivered load transformation applied to the expanded Craig-Bampton coordinates and accelerations.

## Install from this repository

Python 3.12+ is required. From the repository root:

```bash
uv sync
uv run modeset --help
```

Install the local package into the current environment with:

```bash
uv pip install ./packages/modeset
```

Build a local wheel with:

```bash
uv build --package modeset
```

This package is published in this repository for local install from `packages/modeset`.

## Reduce one delivery

```bash
uv run modeset reduce data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --out /tmp/outboard_reduced
```

The output directory holds the reduced OP4 matrices, the B-set expansion, the reduced output and load transformations, and the identity tables.

Keep selected B-set grids physical with `--keep-grid`. Repeat the flag as needed. A grid can be named as `GRID` or `GRID.COMP`. Keep a local patch around the load with `--patch-grids`. The ShockSat delivery defaults to an 81-grid patch. Pass `--patch-grids 0` to reduce the whole B-set. Add an optional load residual with `--load-residual boundary`.

```bash
uv run modeset reduce data/craig_bampton_deliveries/shocksat --modes 24 --out /tmp/shocksat_reduced
```

## Check one delivery

```bash
uv run modeset check data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --cutoff 50 --out /tmp/outboard_check.json
uv run modeset check data/craig_bampton_deliveries/plate_large_bset --modes 17 --out /tmp/plate_check.json
uv run modeset check data/craig_bampton_deliveries/shocksat --modes 24 --cutoff 150 --out /tmp/shocksat_check.json
```

`check` exits with status 1 when a required case fails.

## Couple two deliveries

Craig-Bampton models are meant to be joined. `couple` matches the physical B-set by grid and component, sets those displacements equal, computes characteristic constraint modes from the assembled interface, and keeps the same interface-mode amplitudes on both sides. Physical B-set displacement is recovered by expanding that shared basis. Interface force on each side is recovered with that delivery's load transformation.

```bash
uv run modeset couple data/craig_bampton_deliveries/plate1_cb data/craig_bampton_deliveries/plate2_cb --modes 13 --out /tmp/plates_coupled
uv run modeset check-couple data/craig_bampton_deliveries/plate1_cb data/craig_bampton_deliveries/plate2_cb --modes 13 --out /tmp/plates_couple_check.json
```

The two deliveries must name the same B-set grid and component pairs. `check-couple` exits with status 1 when a required case fails.

## Library

```python
from modeset import check_delivery, couple_deliveries, read_delivery, recover_bset_displacement, recover_force, reduce_bset

delivery = read_delivery("data/craig_bampton_deliveries/shocksat")
reduced = reduce_bset(delivery, n_keep=24)
q_cb = reduced.transform @ q_red
bset = recover_bset_displacement(delivery, q_cb)
force = recover_force(delivery, q_cb, q_cb_ddot)
report = check_delivery(delivery, n_keep=24, cutoff_hz=150.0)
```

`recover_force` uses the acceleration form `f = L_a q_ddot + L_d q` when the delivery provides those matrices. A displacement-form load transformation is used when that is what the delivery provides. The generalized force on the reduced interface modes is the physical force projected onto those modes. The recovered nodal B-set force comes from the load transformation.

## License

MIT. See `LICENSE`. Third-party delivery notices are in `NOTICE.md`.
