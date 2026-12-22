# High B-set delivery

No public Craig-Bampton OP4 with a large B-set was available. This proof generates one from the large plate model, writes OP4 mass and stiffness, and records the grid, B-set, Q-set, and load-point identities.

The B-set has 98 degrees of freedom. The reader loads the OP4 and reduces that B-set. Seventeen interface modes are kept because that is the smallest count that passed the interface-load band gate on this model.

```bash
uv run python -m proofs.high_bset_delivery.run_delivery
```

This delivery is generated from the plate model. It is not an external Nastran model.
