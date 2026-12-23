# vibekit

`vibekit` is a small open-source toolbox for vibration time histories. It checks a CSV before the reduction is trusted, computes a Welch ASD and RMS, and compares that ASD to a breakpoint spec. The same path runs on one file or a whole folder.

This is the first slice of a structural-dynamics toolkit: repeated preliminary analysis that engineers otherwise recode for every test or lab script.

## What it does

- **Preflight.** Sample rate, Nyquist, NaNs, time gaps, DC offset, clipping, stuck samples, and crest factor.
- **PSD / ASD.** Hann-window Welch density, frequency resolution, and band RMS from the spectrum.
- **Spec compare.** Log-log interpolation of a breakpoint ASD, bin-by-bin exceedance, and measured vs spec RMS.
- **Batch.** One summary table for every CSV in a folder, including preflight notes.

CSV histories need either a `time_s` column or `--fs`. Spec files are two columns: `frequency_hz,asd`.

## Setup

```bash
uv sync
uv run vibekit --help
```

Python 3.12+ is required.

## Example

Regenerate the sample runs, then check, reduce, and compare:

```bash
uv run python examples/make_examples.py
uv run vibekit check examples/runs/under_spec.csv --unit g
uv run vibekit psd examples/runs/under_spec.csv --unit g --out /tmp/under_asd.csv
uv run vibekit compare examples/runs/under_spec.csv --spec examples/random_spec.csv --unit g --tolerance 0.5
uv run vibekit check examples/runs/clipped.csv --unit g --full-scale 1.5
uv run vibekit batch examples/runs --spec examples/random_spec.csv --unit g --tolerance 0.5 --out /tmp/batch.csv
```

`compare` and `batch` exit with status 1 when a channel exceeds the spec or fails preflight. Pass `--full-scale` only when it matches that record's DAQ range. Random-vibe ASD bins scatter around the true density, so a screening compare usually needs a tolerance or an averaging choice that matches the lab procedure.

## Library

```python
from vibekit import compare_to_spec, load_history, load_spec, run_preflight, welch_asd

history = load_history("run.csv")
report = run_preflight(history)
spectrum = welch_asd(history.channels["accel_g"], history.sample_rate_hz, unit="g")
comparison = compare_to_spec(spectrum, load_spec("spec.csv"))
```

## Tests

```bash
uv sync --all-packages
uv run pytest
```

## Limits of this slice

- CSV only. No UFF, UNV, or DAQ binary readers yet.
- ASD and RMS only. No FRF, coherence, SRS, or fatigue.
- Spec compare is a screening check, not a substitute for a qualified test procedure.

## B-set reduction package

`modeset` is a separate package from the vibration time-history tools. It reads a Craig-Bampton delivery, reduces the physical B-set, and recovers physical interface displacement and force through the output and load transformations.

```bash
uv sync --all-packages
uv run --package modeset modeset reduce data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --out /tmp/outboard_reduced
uv run --package modeset modeset check data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --cutoff 50 --out /tmp/outboard_check.json
```

See `packages/modeset/README.md`.

## B-set reduction note

`papers/reducing_the_craig_bampton_bset.tex` explains the boundary-set reduction and the recovery of physical interface displacement and force for coupled loads work. The compiled note is `papers/reducing_the_craig_bampton_bset.pdf`.

## B-set recovery proof

`proofs/bset_recovery` runs a separate model-reduction check. It reduces a Craig-Bampton interface and recovers the physical B-set displacement and interface force. See `proofs/bset_recovery/README.md`.

The frequency-band and broadband check is `uv run python -m proofs.bset_recovery.frequency_suite`. It keeps the smallest interface-mode count that passes the band gate.

Two plates can be reduced on the same interface basis and then coupled with:

```bash
uv run python -m proofs.bset_recovery.couple
```

A real Nastran Craig-Bampton delivery is in `data/craig_bampton_deliveries/pyyeti_outboard`. Read it and reduce its B-set with:

```bash
uv run python -m proofs.real_cb_delivery.run_delivery
```

A generated high B-set delivery is written and read with:

```bash
uv run python -m proofs.high_bset_delivery.run_delivery
```

The NASA ShockSat Craig-Bampton delivery, with a 1,716 degree-of-freedom B-set, is read and reduced with:

```bash
uv run python -m proofs.shocksat_delivery.run_delivery
uv run python -m proofs.shocksat_delivery.force_local
```

The publishing outline and validation suite are in `docs/mode-set-tool-plan.md`.

## License

MIT
