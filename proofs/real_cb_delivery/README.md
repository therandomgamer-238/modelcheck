# Real Craig-Bampton delivery

This check reads the pyYeti outboard external superelement: a Siemens Nastran 2020 OP4, the assembly grids, the B-set, the Q-set, and the recovery tables.

The B-set is grids 3, 11, 19, and 27, components 1 through 6. The Q-set is SPOINTs 1995001 through 1995022. The OP4 A-set order is B-set, then Q-set.

The delivered deck has no force cards. The check applies a unit force at boundary grid 3, component 1, and at omitted interior grid 1, component 3. Displacement is recovered with `mug1`. Element force is recovered with `mef1`.

```bash
uv run python -m proofs.real_cb_delivery.run_delivery
```

Results are written to `proofs/real_cb_delivery/delivery_results.json`. The B-set has 24 degrees of freedom, so this checks the delivery path rather than high B-set scaling.
