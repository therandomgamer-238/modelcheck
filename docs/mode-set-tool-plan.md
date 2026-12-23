# Open-source mode-set tool: outline and validation suite

The tool accelerates coupled-loads mode sets by reducing a delivered Craig-Bampton B-set and keeping the physical recovery path. A mode set here means the retained Craig-Bampton coordinates, the grid and component identities, and the transformations that recover displacement and force.

The plate proof showed that characteristic constraint modes can replace a large physical B-set. The remaining product is a reader, a reducer, a recovery path, and a suite that checks the result across a frequency band and under broadband force input.

## What the tool does

1. Read a Craig-Bampton delivery: OP4 mass and stiffness, assembly grids, B-set, Q-set, and recovery tables.
2. Keep the identities an engineer applies loads and recovers results against: grid, component, SPOINT, and load point.
3. Reduce the physical B-set with characteristic constraint modes.
4. Solve in the smaller coordinate set.
5. Expand back to the physical B-set and recover displacement with the output transformation and force with the load transformation.
6. Couple two deliveries by matching the physical B-set, or by a B-set map when the grid IDs differ, then reduce both sides below the full interface set on one shared basis.
7. After coupling, solve the coupled reduced model, expand the shared interface, and recover physical B-set displacement and interface force from each side.

A load point is a grid and component where a force may be applied, including an omitted interior degree of freedom. The force is projected onto the reduced coordinates. The solve set does not grow just because the force is not on the B-set.

## What is already checked

| Check | Model | Result |
| --- | --- | --- |
| Single-frequency recovery | Plate proof, 34 and 98 B-set degrees of freedom | 9 interface modes held frequency, tip response, B-set displacement, and interface force |
| Frequency band and broadband force | Plate proof, 247 to 10285 Hz | 9 interface modes failed the interface-load gate. 13 modes passed: interface-load displacement FRF RMS error 4.6 percent |
| Reduced B-set coupling | Two plates, same 13 interface modes | Coupled size 37 against 58. Frequency error 0.018 percent. Net interface-force error 0.0003 percent |
| Real OP4 delivery | pyYeti outboard, Nastran 2020 | OP4, grids, B-set, Q-set, and recovery tables read. 6 interface modes held the band through 50 Hz |
| High B-set delivery | Generated plate OP4, 98 B-set degrees of freedom | OP4, identities, `mug1`, and interface-force LTMs read back. 17 interface modes hold the tip and interface loads, including omitted-interior force recovery |
| Public high B-set delivery | NASA ShockSat1, 1,716 B-set degrees of freedom | Craig-Bampton OP4 matches the full model to 0.35 percent. 24 interface modes hold frequency and displacement. An 81-grid physical patch plus 24 modes gives 558 degrees of freedom and holds local nodal force inside 10 percent. |

The real deliveries are in `data/craig_bampton_deliveries/pyyeti_outboard` and `data/craig_bampton_deliveries/shocksat`. The pyYeti B-set has 24 degrees of freedom. The ShockSat B-set has 1,716.

## Validation suite

Each case keeps the Craig-Bampton model as the reference.

1. **Identities.** B-set grid and component, Q-set SPOINT, recovery grids, and load points survive the reduction.
2. **Modes.** Frequency error and MAC over the retained band.
3. **Frequency response.** Normalized RMS error of the complex response across the band, at each load point.
4. **Broadband force.** Flat force power spectral density over the same band. Compare RMS displacement, RMS recovered force, and RMS net interface force.
5. **Recovery.** Physical B-set displacement, and force from the delivered load transformation or from the component residual.
6. **Baselines.** Rigid interface and a low-order polynomial interface, so a small coordinate count is not accepted by itself.

The interface-mode count is the smallest count that passes the band gate. On the 34 degree-of-freedom plate B-set that count is 13. On the 98 degree-of-freedom plate B-set that count is 17.

## Package outline

- `delivery`: read OP4, ASM, and PCH, and build the identity tables.
- `reduce`: characteristic constraint modes and the reduced mass and stiffness.
- `recover`: expand the B-set, apply output and load transformations, and project load-point forces.
- `check`: the suite above, with a written pass or fail for each case.
- `couple`: match two deliveries on the physical B-set, or on a B-set map, assemble, and reduce both sides below the full interface set on one shared basis.
- Command line: reduce one delivery, couple two deliveries, then solve, expand, recover, modal, and contribution. `--check` runs the Craig-Bampton versus reduced Craig-Bampton gate only when requested.

Nastran remains the usual way to create the Craig-Bampton delivery. This tool starts from that delivery.

## Publishing sequence

1. Keep the plate proof, the coupling check, and the real delivery as regression cases.
2. The plate interface-load band gate is closed by selecting the interface-mode count from that gate.
3. The ShockSat Craig-Bampton OP4 checks a public model with a 1,716 degree-of-freedom B-set. Local interface-force recovery on that B-set uses an 81-grid physical patch around the load, so the reduced model stays much smaller than the delivered B-set.
4. Package the reader, reducer, recovery, and checker separately from the vibration time-history tools.
5. Published in this repository with the method note, the suite results, and the delivery license notices. `modeset` installs from `packages/modeset`. The method note is `papers/reducing_the_craig_bampton_bset.tex`. Suite results are in `docs/modeset-suite-results.md`. Delivery license notices are in `docs/delivery-licenses.md`.

## Commands

```bash
uv sync
uv run modeset --help
uv run python -m proofs.bset_recovery.run_proof
uv run python -m proofs.bset_recovery.frequency_suite
uv run python -m proofs.real_cb_delivery.run_delivery
uv run python -m proofs.bset_recovery.couple
uv run python -m proofs.high_bset_delivery.run_delivery
uv run python -m proofs.shocksat_delivery.run_delivery
uv run python -m proofs.shocksat_delivery.force_local
uv run modeset check data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --cutoff 50
uv run modeset check data/craig_bampton_deliveries/plate_large_bset --modes 17
uv run modeset check data/craig_bampton_deliveries/shocksat --modes 24 --cutoff 150
uv run modeset couple data/craig_bampton_deliveries/plate1_cb data/craig_bampton_deliveries/plate2_cb --modes 13 --out /tmp/plates_coupled
uv run modeset solve /tmp/plates_coupled --freq 400 --load-point tip --side right --out /tmp/plates_solve
uv run modeset expand /tmp/plates_solve --out /tmp/plates_expand
uv run modeset recover /tmp/plates_expand --out /tmp/plates_recover
uv run modeset check-couple data/craig_bampton_deliveries/plate1_cb data/craig_bampton_deliveries/plate2_cb --modes 13
uv run modeset modal data/craig_bampton_deliveries/pyyeti_outboard --modes 6
uv run modeset contribution data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --freq 20 --load-point boundary
uv run modeset modal data/craig_bampton_deliveries/plate1_cb data/craig_bampton_deliveries/plate2_cb --modes 13
```
