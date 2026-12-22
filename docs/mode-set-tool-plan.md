# Open-source mode-set tool: outline and validation suite

The tool accelerates coupled-loads mode sets by reducing a delivered Craig-Bampton B-set and keeping the physical recovery path. A mode set here means the retained Craig-Bampton coordinates, the grid and component identities, and the transformations that recover displacement and force.

The plate proof showed that characteristic constraint modes can replace a large physical B-set. The remaining product is a reader, a reducer, a recovery path, and a suite that checks the result across a frequency band and under broadband force input.

## What the tool does

1. Read a Craig-Bampton delivery: OP4 mass and stiffness, assembly grids, B-set, Q-set, and recovery tables.
2. Keep the identities an engineer applies loads and recovers results against: grid, component, SPOINT, and load point.
3. Reduce the physical B-set with characteristic constraint modes.
4. Solve in the smaller coordinate set.
5. Expand back to the physical B-set and recover displacement with the output transformation and force with the load transformation.

A load point is a grid and component where a force may be applied, including an omitted interior degree of freedom. The force is projected onto the reduced coordinates. The solve set does not grow just because the force is not on the B-set.

## What is already checked

| Check | Model | Result |
| --- | --- | --- |
| Single-frequency recovery | Plate proof, 34 and 98 B-set degrees of freedom | 9 interface modes held frequency, tip response, B-set displacement, and interface force |
| Frequency band and broadband force | Plate proof, 247 to 10285 Hz | 9 interface modes failed the interface-load gate. 13 modes passed: interface-load displacement FRF RMS error 4.6 percent |
| Reduced B-set coupling | Two plates, same 13 interface modes | Coupled size 37 against 58. Frequency error 0.018 percent. Net interface-force error 0.0003 percent |
| Real OP4 delivery | pyYeti outboard, Nastran 2020 | OP4, grids, B-set, Q-set, and recovery tables read. 6 interface modes held the band through 50 Hz |
| High B-set delivery | Generated plate OP4, 98 B-set degrees of freedom | OP4 and identities read back. 17 interface modes were required for the interface-load band gate |

The real delivery is in `data/craig_bampton_deliveries/pyyeti_outboard`. Its B-set has 24 degrees of freedom, so it checks the delivery path. It does not check high B-set scaling.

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
- Command line: reduce one delivery and write the reduced matrices plus the identity tables.

Nastran remains the usual way to create the Craig-Bampton delivery. This tool starts from that delivery.

## Publishing sequence

1. Keep the plate proof, the coupling check, and the real delivery as regression cases.
2. The plate interface-load band gate is closed by selecting the interface-mode count from that gate.
3. A generated 98 degree-of-freedom B-set OP4 checks the high B-set delivery path. An external Nastran model with a high B-set is still missing. NASA ShockSat is public, but no public OP4 was found, and this environment has no Nastran.
4. Package the reader, reducer, recovery, and checker separately from the vibration time-history tools.
5. Publish with the method note, the suite results, and the delivery license notices.

## Commands

```bash
uv sync
uv run python -m proofs.bset_recovery.frequency_suite
uv run python -m proofs.real_cb_delivery.run_delivery
uv run python -m proofs.bset_recovery.couple
uv run python -m proofs.high_bset_delivery.run_delivery
```
