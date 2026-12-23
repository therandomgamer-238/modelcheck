# ShockSat Craig-Bampton delivery status

CRO-7 still needs a Craig-Bampton OP4 from a public finite-element model with a large B-set. The pyYeti outboard delivery is a real Nastran OP4, and its B-set has 24 degrees of freedom. The 98 degree-of-freedom plate OP4 was generated from the plate proof, not from an external model.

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

The bottom face of the bottom box has 286 grids within 0.15 inch of the minimum structural z. That face is the candidate B-set, 1,716 degrees of freedom if all six components are retained.

## What is still open

A Craig-Bampton OP4 was not written. MYSTRAN 15.2 could not factor this model: the banded Lanczos matrix needed about 813 GB. MYSTRAN 19 solved the modes with SuperLU. The same MYSTRAN 19 run hung when `OUTPUT4` was requested for `KGG,MGG` or `KLL,MLL`, and the OP4 file stayed empty. This environment has no Nastran, so the ShockSat Craig-Bampton delivery is not finished.
