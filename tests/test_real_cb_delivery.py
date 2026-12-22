"""The public Nastran delivery keeps its identities through B-set reduction."""

from proofs.real_cb_delivery.run_delivery import (
    characteristic_basis,
    frequency_check,
    identity,
    load_delivery,
    reduce_delivery,
)


def test_delivery_identities_and_reduced_frequencies():
    model = load_delivery()
    ids = identity()
    assert len(ids["bset"]) == 24
    assert ids["bset"][0] == {"grid": 3, "component": 1}
    assert ids["qset"][0]["spoint"] == 1995001
    assert ids["qset"][-1]["spoint"] == 1995022
    assert ids["load_points"][0]["grid"] == 3
    assert ids["load_points"][1]["where"] == "omitted interior degree of freedom"

    reduced = reduce_delivery(model, characteristic_basis(model, 6))
    assert reduced["mass"].shape == (28, 28)
    check = frequency_check(model, reduced)
    assert check["compared_modes"] == 16
    assert check["max_frequency_error"] < 0.001
