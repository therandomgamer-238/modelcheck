# modelcheck

This repository holds two structural-dynamics tools.

- **vibekit.** Vibration time-history preflight, Welch ASD and RMS, and a breakpoint-spec compare.
- **modeset.** Craig-Bampton B-set reduction and two-model coupling that still recover physical interface displacement and force.

Python 3.12+ is required.

## Setup

```bash
uv sync
uv run vibekit --help
uv run modeset --help
```

`modeset` is a separate package in `packages/modeset`. Install that package from this tree with `uv pip install ./packages/modeset`. See `packages/modeset/README.md`.

## vibekit

`vibekit` checks a CSV before the spectrum is trusted, computes a Welch ASD and RMS, and compares that ASD to a breakpoint spec. The same path runs on one file or a whole folder.

- **Preflight.** Sample rate, Nyquist, NaNs, time gaps, DC offset, clipping, stuck samples, and crest factor.
- **PSD / ASD.** Hann-window Welch density, frequency resolution, and band RMS from the spectrum.
- **Spec compare.** Log-log interpolation of a breakpoint ASD, bin-by-bin exceedance, and measured vs spec RMS.
- **Batch.** One summary table for every CSV in a folder, including preflight notes.

CSV histories need either a `time_s` column or `--fs`. Spec files are two columns: `frequency_hz,asd`.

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

```python
from vibekit import compare_to_spec, load_history, load_spec, run_preflight, welch_asd

history = load_history("run.csv")
report = run_preflight(history)
spectrum = welch_asd(history.channels["accel_g"], history.sample_rate_hz, unit="g")
comparison = compare_to_spec(spectrum, load_spec("spec.csv"))
```

Limits of this slice:

- CSV only. No UFF, UNV, or DAQ binary readers yet.
- ASD and RMS only. No FRF, coherence, SRS, or fatigue.
- Spec compare is a screening check, not a substitute for a qualified test procedure.

## modeset

`modeset` reads Craig-Bampton deliveries, reduces the physical B-set with characteristic constraint modes, couples two models on a shared B-set, and recovers physical interface displacement and force through the output and load transformations. Coupled reduction keeps fewer interface modes than the delivered B-set. A B-set map joins Nastran pairs whose two deliveries do not share grid IDs.

```bash
uv run modeset reduce data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --out /tmp/outboard_reduced
uv run modeset check data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --cutoff 50 --out /tmp/outboard_check.json
uv run modeset check data/craig_bampton_deliveries/plate_large_bset --modes 17
uv run modeset check data/craig_bampton_deliveries/shocksat --modes 24 --cutoff 150
uv run modeset couple data/craig_bampton_deliveries/plate1_cb data/craig_bampton_deliveries/plate2_cb --modes 13 --out /tmp/plates_coupled
uv run modeset solve /tmp/plates_coupled --freq 400 --load-point tip --side right --out /tmp/plates_solve
uv run modeset expand /tmp/plates_solve --out /tmp/plates_expand
uv run modeset recover /tmp/plates_expand --out /tmp/plates_recover
uv run modeset modal data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --mode 1
uv run modeset contribution data/craig_bampton_deliveries/pyyeti_outboard --modes 6 --freq 20 --load-point boundary
uv run modeset modal /tmp/plates_coupled --mode 1
uv run modeset contribution /tmp/plates_coupled --freq 400 --load-point tip --side right
uv run modeset check-couple data/craig_bampton_deliveries/plate1_cb data/craig_bampton_deliveries/plate2_cb --modes 13
uv run modeset ui
```

`modeset ui` opens a local interface at `http://127.0.0.1:8765`. Choose one model or two components, then use Modes or Response. Recovered results include interface displacement and force.

The method note is `papers/reducing_the_craig_bampton_bset.tex`. The compiled note is `papers/reducing_the_craig_bampton_bset.pdf`. Suite results are in `docs/modeset-suite-results.md`. Delivery license notices are in `docs/delivery-licenses.md`.

## B-set recovery proof

`proofs/bset_recovery` reduces a Craig-Bampton interface and recovers the physical B-set displacement and interface force. See `proofs/bset_recovery/README.md`.

The frequency-band and broadband check is `uv run python -m proofs.bset_recovery.frequency_suite`. It keeps the smallest interface-mode count that passes the band gate.

The plate proof still couples two internally built plates with:

```bash
uv run python -m proofs.bset_recovery.couple
```

The packaged path reads two Craig-Bampton deliveries and couples them with `modeset couple`. Rebuild those plate component deliveries with:

```bash
uv run python -m proofs.plate_component_delivery.write_delivery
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

The publishing outline and validation suite are in `docs/mode-set-tool-plan.md`. ShockSat delivery status is in `docs/shocksat-delivery-status.md`.

## Tests

```bash
uv run pytest
```

## License

The software in this repository is MIT-licensed. See `LICENSE`. The pyYeti and ShockSat deliveries keep their own notices in `docs/delivery-licenses.md`.
