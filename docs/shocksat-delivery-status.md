# ShockSat Craig-Bampton delivery status

The public high B-set delivery is the NASA ShockSat1 Craig-Bampton model in `data/craig_bampton_deliveries/shocksat`.

## Public model

NASA ShockSat1 is public at https://nescacademy.nasa.gov/workshops/ShockSat/ShockSat1. The finite-element deck is inside `FEM_and_CAD.zip`. The structural deck used here is `FEM/FEM_20211021/`:

- 67,720 grids
- 67,366 CQUAD4, 428 CTRIA3, 166 CBUSH, 187 RBE2, 80 CONM2
- free-free modal deck `Modes.dat`, modes requested to 225 Hz
- published correlated FEM frequencies begin at 54.44 Hz, 70.93 Hz, and 73.32 Hz

The modal and shock instrumentation cards were left out of the solver run. MYSTRAN rejected chained RBE2 connections between those cards and the structure.

## Solver run

MYSTRAN 19.0.0 ran the structural deck with `PARAM,K6ROT,100.`. The free-free frequencies were:

| Mode | MYSTRAN (Hz) | Published FEM (Hz) |
| --- | --- | --- |
| 1-6 | near 0 | rigid-body, free-free |
| 7 | 55.06 | 54.44 |
| 8 | 73.72 | 70.93 |
| 9 | 74.39 | 73.32 |

MYSTRAN hung while writing `OUTPUT4` for this model, and the OP4 file stayed empty. The L-set stiffness and mass scratch files from that run were kept. Those matrices have 399,054 degrees of freedom. 202,148 of them, mostly rotations, have zero mass. The fixed-interface eigenproblem still returns the low-frequency modes.

## Craig-Bampton delivery

The B-set is the bottom face of the bottom box: 286 grids within 0.15 inch of the minimum structural z, components 1 through 6, 1,716 degrees of freedom. The Q-set is 48 fixed-interface modes up to 348 Hz, SPOINTs 8000001 through 8000048. The Craig-Bampton model has 1,764 degrees of freedom.

The same L-set matrices give free-free modes at 55.06 Hz, 73.72 Hz, and 74.39 Hz. The Craig-Bampton model matches the first 8 elastic modes of that full model to 0.35 percent. The minimum B-set MAC is 0.9998.

Load points:

- boundary: grid 1020300, component 3, on the B-set
- interior: grid 7000001, component 3, the top of the model, an omitted degree of freedom

`mug1` recovers those displacements. `ltm_a` and `ltm_d` recover the physical B-set force.

## Reduction

The check band is 38.6 Hz to 150 Hz, with 2 percent structural damping.

| Interface modes | Reduced size | What it holds |
| --- | --- | --- |
| 24 | 72 | Frequency error 0.016 percent. Boundary displacement FRF error 3.4 percent. Interior displacement FRF error 0.039 percent. Net vertical interface-force RMS error 0.014 percent for the boundary load. |
| 1016 | 1064 | Local interface-force FRF error 0.010 percent for the boundary load and 0.010 percent for the interior load. |

A force applied on this B-set is recovered as a local nodal force only after most of the interface modes are kept. Net interface force and displacement do not need that many modes. The plate proofs reached the local-force gate with a much smaller fraction of the B-set.

Keeping the loaded boundary grid physical changes the driven-force result. With 24 interface modes and that one grid left physical, the reduced model has 78 degrees of freedom. The driven-point force FRF error is 0.0024 percent. The same 24 modes with the whole B-set reduced miss that driven force by 99 percent. The unloaded boundary reactions are still wrong: their error is 45 percent of the total interface-force norm.

A physical patch around the load improves those reactions. The 49 nearest B-set grids plus 24 interface modes give 366 degrees of freedom and a reaction-force error of 7.7 percent of the total force. The 81 nearest grids give 558 degrees of freedom and 2.3 percent.

Unpatched characteristic modes still need most of the B-set for local boundary force. One 20 Hz boundary-load residual plus 24 modes recovers the named boundary load and the interior load at 73 degrees of freedom, but unused second loads miss the force gate: a nearby unused vertical load has 99.9 percent force FRF error. The packaged checker defaults to the 81-grid patch and holds the 10 percent local-force gate on the delivered load points: boundary force FRF error 2.2 percent, interior force FRF error 9.4 percent. The residual remains optional. Physical B-set displacement and load-transformation force recovery stay in place.

Rebuild the delivery from the MYSTRAN scratch files with:

```bash
uv run python -m proofs.shocksat_delivery.build_delivery
```

Read the written OP4 and repeat the reduction check with:

```bash
uv run python -m proofs.shocksat_delivery.run_delivery
```

The local-force patch check is:

```bash
uv run python -m proofs.shocksat_delivery.force_local
uv run modeset check data/craig_bampton_deliveries/shocksat --modes 24 --cutoff 150
```
