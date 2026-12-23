# B-set reduction and recovery proof

This proof asks whether a Craig-Bampton B-set can be reduced with characteristic constraint modes while physical interface displacement and interface force stay recoverable.

The model is two plane-stress plates, clamped at one end, sharing a vertical interface. The run compares plain Craig-Bampton, a rigid interface, a polynomial interface, and characteristic-constraint reductions with several mode counts.

Recovery path:

1. Solve in the reduced coordinates.
2. Expand the interface-mode amplitudes back to the physical B-set.
3. Recover interior displacement with the Craig-Bampton output transformation.
4. Recover the plate-1 interface force with the load transformation matrix built from the plate-1 mass and stiffness rows and the Craig-Bampton basis.

```bash
uv run python -m proofs.bset_recovery.run_proof
```

The metrics are written to `proofs/bset_recovery/results.json`.

The frequency-band and broadband check is:

```bash
uv run python -m proofs.bset_recovery.frequency_suite
```

That run applies a force at the tip load point and at an interface load point from 247 Hz to 10285 Hz, then forms broadband RMS values from a flat force spectrum. It keeps the smallest interface-mode count that passes the band gate. Results are written to `proofs/bset_recovery/frequency_suite_results.json`.

The coupling check reduces each plate on the same interface basis and then shares those interface amplitudes:

```bash
uv run python -m proofs.bset_recovery.couple
```

The packaged two-delivery path is `modeset couple` and `modeset check-couple`, using `data/craig_bampton_deliveries/plate1_cb` and `data/craig_bampton_deliveries/plate2_cb`.
