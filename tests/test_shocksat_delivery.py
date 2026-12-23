"""The ShockSat delivery keeps a 1,716 degree-of-freedom B-set through reduction."""

from proofs.shocksat_delivery.run_delivery import (
    characteristic_basis,
    frequency_check,
    load_delivery,
    reduce_delivery,
)


def test_shocksat_identities_and_reduced_frequencies():
    model = load_delivery()
    identity = model["identity"]
    assert model["n_bset"] == 1716
    assert len(identity["bset_grids"]) == 286
    assert identity["bset"][0]["component"] == 1
    assert identity["qset"][0]["spoint"] == 8000001
    assert identity["qset"][-1]["spoint"] == 8000048
    assert identity["load_points"][0]["where"] == "B-set degree of freedom"
    assert identity["load_points"][1]["where"] == "omitted interior degree of freedom"
    assert identity["max_frequency_error"] < 0.01
    assert identity["min_bset_mac"] > 0.99

    reduced = reduce_delivery(model, characteristic_basis(model, 24))
    assert reduced["mass"].shape[0] == model["n_qset"] + 24
    check = frequency_check(model, reduced, cutoff_hz=150.0)
    assert check["compared_modes"] >= 8
    assert check["max_frequency_error"] < 0.01
