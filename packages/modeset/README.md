# modeset

`modeset` reads a delivered Craig-Bampton model, reduces the physical B-set with characteristic constraint modes, and recovers physical interface displacement and force.

The solve coordinates can be smaller than the delivered B-set. The reported interface quantities stay physical: B-set displacement from the retained interface modes, and interface force from the delivered load transformation.

Nastran remains the usual way to create the Craig-Bampton delivery. This package starts from that delivery.

## What it does

- **delivery.** Read OP4 mass and stiffness, ASM grids, PCH recovery maps, and identity tables.
- **reduce.** Characteristic constraint modes and the reduced mass and stiffness.
- **recover.** Expand the B-set, apply output and load transformations, and project load-point forces.
- **check.** Identities, modes, frequency response, broadband force, recovery, and a rigid-interface baseline, each with a written pass or fail.

## Setup

From the repository root:

```bash
uv sync --all-packages
uv run --package modeset modeset --help
```

## Reduce one delivery

```bash
uv run --package modeset modeset reduce data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --out /tmp/outboard_reduced
```

The output directory holds the reduced OP4 matrices, the B-set expansion, the reduced output and load transformations, and the identity tables.

## Check one delivery

```bash
uv run --package modeset modeset check data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --out /tmp/outboard_check.json
```

`check` exits with status 1 when a required case fails.

## Library

```python
from modeset import check_delivery, read_delivery, recover_force, reduce_bset

delivery = read_delivery("data/craig_bampton_deliveries/shocksat")
reduced = reduce_bset(delivery, n_keep=24)
report = check_delivery(delivery, n_keep=24, cutoff_hz=150.0)
```
