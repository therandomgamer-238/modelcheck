"""Band selection and reduced-B-set coupling checks."""

from proofs.bset_recovery.couple import couple_reduced_plates
from proofs.bset_recovery.frequency_suite import GATE


def test_reduced_plates_couple_and_recover_the_interface():
    result = couple_reduced_plates(n_keep=6, nx_half=6, ny=4)
    assert result["coupled_reduced_dof"] < result["physical_craig_bampton_dof"]
    assert result["max_frequency_error"] < 0.02
    assert result["tip_displacement_relative_error"] < 0.05
    assert result["net_interface_force_relative_error"] < 0.05
    assert result["recovered_bset_from_modes"] == 6


def test_band_gate_matches_the_proof_frequency_limit():
    assert GATE["displacement_frf_rms_error"] == 0.05
    assert GATE["max_frequency_error"] == 0.01
