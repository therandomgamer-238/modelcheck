# pyYeti outboard Craig-Bampton delivery

These files are the Siemens Nastran 2020 external-superelement delivery from the pyYeti coupled-loads tutorial:

- Source: https://github.com/twmacro/pyyeti/tree/master/pyyeti/tests/cla_test_data_2020
- License: BSD-3-Clause, see `LICENSE.pyyeti.txt`
- Copyright: pyYeti Developers

The delivery is a real Nastran `SOL 103` Craig-Bampton model, not the plate proof. It is a small space-station outboard component:

- B-set: grids 3, 11, 19, and 27, components 1 through 6
- Q-set: SPOINTs 1995001 through 1995022
- A-set order in the OP4: B-set first, then Q-set
- Recovery: `mug1` displacement output transformation for 26 grids, and `mef1` element-force load transformation for the CBAR elements

The physical B-set has 24 degrees of freedom. This delivery checks OP4 reading, grid and set identities, load-point projection, and recovery. It is not a high B-set scaling case.
