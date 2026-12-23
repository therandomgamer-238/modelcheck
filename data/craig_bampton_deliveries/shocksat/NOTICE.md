# ShockSat Craig-Bampton delivery

This delivery is reduced from the public NASA ShockSat1 finite-element model:

- Source: https://nescacademy.nasa.gov/workshops/ShockSat/ShockSat1
- Program page: https://nescacademy.nasa.gov/workshops/ShockSat
- Deck: `FEM/FEM_20211021` structural model, instrumentation cards omitted
- Matrices: MYSTRAN 19 L-set stiffness and mass. MYSTRAN hung while writing `OUTPUT4`, so the Craig-Bampton matrices were formed from the solver scratch files.

NASA released ShockSat1 as a public-domain shock-prediction testbed. The NESC Academy page states that the structure is unprotected by proprietary or secret restrictions and that the released materials are meant to advance shock prediction in the public domain. Cite NASA ShockSat1 and the NESC Academy source when this delivery is reused.

The B-set is the bottom face of the bottom box: 286 grids within 0.15 inch of the minimum structural z, components 1 through 6, 1,716 degrees of freedom. The Q-set is 48 fixed-interface modes, SPOINTs 8000001 through 8000048. A-set order in the OP4 is B-set, then Q-set.

Load points are grid 1020300 component 3 on the B-set, and grid 7000001 component 3 at the top of the model.

`mug1` recovers displacement at the B-set degrees of freedom and at the interior load grid. `ltm_a` and `ltm_d` recover the physical B-set force from the acceleration and displacement form

`f_b = ltm_a q_ddot + ltm_d q`.

The model geometry and bulk data remain NASA ShockSat1 data. This directory stores only the reduced delivery and the identities needed to read it.
