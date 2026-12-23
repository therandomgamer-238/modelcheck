# Large-plate Craig-Bampton delivery

This delivery is generated in this repository from the large two-plate Craig-Bampton model used by `proofs/high_bset_delivery`.

- Source: `proofs/bset_recovery` plate model
- License: MIT, same as this repository
- B-set: 98 degrees of freedom
- Q-set: 24 fixed-interface modes
- A-set order in the OP4: Q-set, then B-set

The OP4 holds mass and stiffness. Identity tables keep the B-set grids and components, the Q-set SPOINTs, and the tip and interface load points. Force recovery for omitted interior loads on this model stays in the plate proof, which builds the output and load transformations from the plate matrices.
