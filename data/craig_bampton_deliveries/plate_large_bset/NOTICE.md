# Large-plate Craig-Bampton delivery

This delivery is generated in this repository from the large two-plate Craig-Bampton model used by `proofs/high_bset_delivery`.

- Source: `proofs/bset_recovery` plate model
- License: MIT, same as this repository
- B-set: 98 degrees of freedom
- Q-set: 24 fixed-interface modes
- A-set order in the OP4: Q-set, then B-set

The OP4 holds mass, stiffness, the output transformation `mug1`, and the plate-1 interface-force load transformations `ltm_a` and `ltm_d`. Identity tables keep the B-set grids and components, the Q-set SPOINTs, recovery rows, grid coordinates, and the tip and interface load points. The omitted tip load is projected through `mug1`. Interface force is recovered with the delivered load transformation.
