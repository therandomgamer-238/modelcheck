# Delivery license notices

The Craig-Bampton deliveries used by `modeset` keep the license of their source. The `modeset` package itself is MIT-licensed.

## Repository software

`vibekit`, `modeset`, the plate proofs, and the generated large-plate delivery are MIT-licensed. See the repository `LICENSE`.

## pyYeti outboard Nastran delivery

Directory: `data/craig_bampton_deliveries/pyyeti_outboard`

- Source: https://github.com/twmacro/pyyeti/tree/master/pyyeti/tests/cla_test_data_2020
- License: BSD-3-Clause
- Copyright: pyYeti Developers
- Notice: `data/craig_bampton_deliveries/pyyeti_outboard/NOTICE.md`
- License text: `data/craig_bampton_deliveries/pyyeti_outboard/LICENSE.pyyeti.txt`

Redistribution of this delivery keeps the pyYeti copyright notice, the BSD conditions, and the disclaimer.

## NASA ShockSat1 Craig-Bampton delivery

Directory: `data/craig_bampton_deliveries/shocksat`

- Source: https://nescacademy.nasa.gov/workshops/ShockSat/ShockSat1
- Program: https://nescacademy.nasa.gov/workshops/ShockSat
- Terms: NASA released ShockSat1 as a public-domain testbed. The structure is unprotected by proprietary or secret restrictions. The released CAD, correlated FEM, and shock data are meant to advance shock prediction in the public domain.
- Notice: `data/craig_bampton_deliveries/shocksat/NOTICE.md`

This repository stores the reduced Craig-Bampton delivery formed from the ShockSat1 structural deck. Cite NASA ShockSat1 when that delivery is reused.

## Generated large-plate delivery

Directory: `data/craig_bampton_deliveries/plate_large_bset`

- Source: the large two-plate model in this repository
- License: MIT
- Notice: `data/craig_bampton_deliveries/plate_large_bset/NOTICE.md`

This OP4 checks a 98 degree-of-freedom B-set delivery path generated from the plate model in this repository.

## Generated plate component deliveries

Directories: `data/craig_bampton_deliveries/plate1_cb` and `data/craig_bampton_deliveries/plate2_cb`

- Source: the two-plate model in this repository
- License: MIT
- Notices: `data/craig_bampton_deliveries/plate1_cb/NOTICE.md` and `data/craig_bampton_deliveries/plate2_cb/NOTICE.md`

These OP4 files are the two Craig-Bampton components used by `modeset couple`. Each has a 34 degree-of-freedom interface B-set with matching grid IDs.
