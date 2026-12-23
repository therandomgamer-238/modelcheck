# Mode-set suite results

These results check a reduced Craig-Bampton B-set against the unreduced Craig-Bampton model. Physical B-set displacement is recovered by expanding the retained interface modes. Interface force is recovered with the delivered load transformation.

The method is in `papers/reducing_the_craig_bampton_bset.tex`. The compiled note is `papers/reducing_the_craig_bampton_bset.pdf`.

Each case keeps the Craig-Bampton model as the reference. The interface-mode count is the smallest count that passes the band gate, except where a ShockSat force check needs a larger set or a physical patch.

## Plate proof, 34 B-set degrees of freedom

Source: `proofs/bset_recovery/results.json` and `proofs/bset_recovery/frequency_suite_results.json`.

The two-plate Craig-Bampton assembly has 58 degrees of freedom. Nine characteristic constraint modes met the single-frequency recovery gate: frequency error 0.51 percent, recovered B-set displacement, nodal interface force, and net interface force. The rigid interface missed that gate, with frequency error 1.79 percent. The polynomial interface also missed it, with frequency error 1.60 percent.

The frequency-band and broadband check runs from 247 Hz to 10285 Hz. Nine interface modes failed the interface-load gate, with interface-load displacement FRF RMS error 12.4 percent. Thirteen modes passed: interface-load displacement FRF RMS error 4.6 percent, reduced size 37.

## Plate proof, 98 B-set degrees of freedom

Source: `proofs/bset_recovery/results_large_bset.json`.

The large-plate Craig-Bampton assembly has 122 degrees of freedom. Nine characteristic constraint modes met the single-frequency recovery gate. The generated OP4 delivery keeps 17 interface modes, the smallest count that passed the interface-load band gate on that model.

## Reduced B-set coupling

Source: `proofs/bset_recovery/coupling_results.json`.

Two plates reduced on the same 13 interface modes couple to 37 degrees of freedom, against 58 for the physical Craig-Bampton assembly. Frequency error is 0.018 percent. Net interface-force error is 0.0003 percent. Physical B-set displacement and plate-1 interface force are recovered after the coupled solve.

The packaged path reads the two plate Craig-Bampton deliveries in `data/craig_bampton_deliveries/plate1_cb` and `data/craig_bampton_deliveries/plate2_cb`. `modeset check-couple` with 13 shared interface modes keeps the coupled size at 37, below the 34 degree-of-freedom physical B-set. Frequency error is 0.018 percent. First-mode B-set displacement error is 0.0003 percent. Left and right interface-force errors are 0.024 percent. After `modeset couple`, the production path is `solve`, `expand`, and `recover`: the coupled reduced model is solved, the shared interface is expanded to the physical B-set, and each side recovers interface displacement and force with its output and load transformations. A B-set map joins deliveries whose interface grids use different IDs, including a renumbered copy of the pyYeti Nastran outboard, and the mapped physical B-set displacements stay equal.

## pyYeti outboard Nastran delivery

Source: `proofs/real_cb_delivery/delivery_results.json`.

The Siemens Nastran 2020 delivery has a 24 degree-of-freedom B-set and a 22 mode Q-set. Six interface modes held the band through 50 Hz. Frequency error is 0.0095 percent. Boundary displacement FRF error is 0.078 percent. Element force is recovered with `mef1`.

## Generated high B-set delivery

Source: `proofs/high_bset_delivery/delivery_results.json`.

The generated plate OP4 has a 98 degree-of-freedom B-set. Seventeen interface modes held frequency error at 0.010 percent. Interface-load displacement FRF error is 2.9 percent. The OP4 now carries `mug1`, `ltm_a`, and `ltm_d`, so the omitted tip load and plate-1 interface force recover through the packaged delivery path.

## NASA ShockSat1 delivery

Source: `proofs/shocksat_delivery/delivery_results.json` and `proofs/shocksat_delivery/force_local_results.json`. Status notes are in `docs/shocksat-delivery-status.md`.

The Craig-Bampton model has a 1,716 degree-of-freedom B-set and matches the full-model elastic frequencies to 0.35 percent. The check band is 38.6 Hz to 150 Hz.

| Interface modes | Reduced size | Result |
| --- | --- | --- |
| 24 | 72 | Frequency error 0.016 percent. Boundary displacement FRF error 3.4 percent. Interior displacement FRF error 0.039 percent. Net vertical interface-force RMS error 0.014 percent for the boundary load. Local interface-force FRF error for that boundary load is 98 percent. |
| 1016 | 1064 | Local interface-force FRF error 0.010 percent for the boundary load and 0.010 percent for the interior load. |

A force applied on this B-set is recovered as a local nodal force only after most of the interface modes are kept. Net interface force and displacement hold with far fewer modes.

Keeping the loaded boundary grid physical changes the driven-force result. With 24 interface modes and grid 1020300 left physical, the reduced model has 78 degrees of freedom. The driven-point force FRF error is 0.0024 percent. The unloaded boundary reactions still have 45 percent error of the total interface-force norm. The 49 nearest B-set grids plus 24 interface modes give 366 degrees of freedom and a reaction-force error of 7.7 percent. The 81 nearest grids give 558 degrees of freedom and 2.3 percent.

Unpatched characteristic constraint modes still need most of the 1,716 B-set modes for local boundary force: 512 modes leave 83 percent boundary-force FRF error, 858 modes leave 37 percent, and 1016 modes reach 0.01 percent. One 20 Hz boundary-load residual plus 24 modes recovers the named boundary load and the interior load, at 73 degrees of freedom. That residual misses unused second loads: a far B-set vertical load has 97 percent force FRF error, a nearby unused vertical load has 99.9 percent, and a horizontal load on the driven grid has 43 percent. The packaged checker therefore defaults to the 81-grid patch. Reduced size is 558. Boundary local-force FRF error is 2.2 percent. Interior local-force FRF error is 9.4 percent. The residual remains optional.

## Packaged checker

`modeset check` runs identities, modes with MAC, frequency response, broadband force, recovery, and rigid-interface plus polynomial baselines against the unreduced Craig-Bampton delivery. Modes below 1 Hz are treated as rigid-body or residual free-free motion and are left out of the frequency comparison. MAC is computed on recovered physical displacement when the delivery has an output transformation.

```bash
uv run modeset check data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --cutoff 50
uv run modeset check data/craig_bampton_deliveries/plate_large_bset --modes 17
uv run modeset check data/craig_bampton_deliveries/shocksat --modes 24 --cutoff 150
```

The outboard check with 6 modes passes. Frequency error is 0.0095 percent. Minimum MAC is 0.999999. Boundary displacement FRF error is 0.037 percent. Force is recovered through `mef1`, with boundary force FRF error 1.4 percent. The rigid baseline frequency error is 29 percent. The polynomial baseline frequency error is 33 percent.

The plate delivery check with 17 modes passes on both the tip and interface load points. Frequency error is 0.010 percent. Minimum MAC is 0.99993. Tip displacement FRF error is 0.0014 percent. Interface displacement FRF error is 1.1 percent. Tip force FRF error is 0.035 percent. Interface force FRF error is 2.1 percent. The rigid baseline frequency error is 362 percent. The polynomial baseline frequency error is 3.5 percent.

The ShockSat check with 24 modes and `--patch-grids 0` holds identities, elastic frequencies, MAC, displacement, and the baselines. Frequency error is 0.0060 percent. Minimum MAC is 0.99979. Boundary local-force FRF error is 98 percent, and boundary broadband force RMS error is 80 percent, so the broadband and recovery force gates fail.

The default ShockSat check with 24 modes uses the 81-grid physical patch and passes. Reduced size is 558. Frequency error is 0.0096 percent. Minimum MAC is 0.99977. Boundary displacement FRF error is 0.058 percent. Interior displacement FRF error is 0.011 percent. Boundary local-force FRF error is 2.2 percent. Interior local-force FRF error is 9.4 percent. Force is recovered through `ltm_a` and `ltm_d`. Physical B-set displacement is expanded from the retained interface modes and the kept patch grids.

## Commands that regenerate these results

```bash
uv run python -m proofs.bset_recovery.run_proof
uv run python -m proofs.bset_recovery.frequency_suite
uv run python -m proofs.bset_recovery.couple
uv run python -m proofs.real_cb_delivery.run_delivery
uv run python -m proofs.high_bset_delivery.run_delivery
uv run python -m proofs.shocksat_delivery.run_delivery
uv run python -m proofs.shocksat_delivery.force_local
uv run modeset check data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --cutoff 50
uv run modeset check data/craig_bampton_deliveries/plate_large_bset --modes 17
uv run modeset check data/craig_bampton_deliveries/shocksat --modes 24 --cutoff 150
uv run modeset check-couple data/craig_bampton_deliveries/plate1_cb data/craig_bampton_deliveries/plate2_cb --modes 13
```
