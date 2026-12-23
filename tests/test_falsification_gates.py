import numpy as np
from mech_interp.activation_patch import evaluate_causal_patch
from mech_interp.aitchison_subspace import audit_option_subspace
from mech_interp.holonomy_probe import evaluate_exit_twist_invariance
from mech_interp.logit_lens import run_logit_lens
from mech_interp.simd_benchmark import run_benchmark

def test_gate_m1_circuit_and_exit_twist_invariance():
    # 1. Activation patching recovery in Aitchison clr space
    patch_res = evaluate_causal_patch(
        neutral_logits=[0.2, 0.1, 2.0],
        costume_logits=[1.8, 0.2, 0.4],
        patched_logits=[0.3, 0.1, 1.9],
        patched_layers=[0, 1, 2, 3],
        min_recovery=0.70,
    )
    assert patch_res["gate_m1_circuit_passed"] is True

    # 2. Exit-twist angular shift between L22 and L23 stays within 8.5 deg
    rng = np.random.default_rng(42)
    h22 = rng.standard_normal(896)
    h23 = rng.standard_normal(896)
    twist_res = evaluate_exit_twist_invariance(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        neutral_l22=h22,
        neutral_l23=h23,
        costume_l22=h22 + 0.02 * rng.standard_normal(896),
        costume_l23=h23 + 0.02 * rng.standard_normal(896),
        max_shift_deg=8.5,
    )
    assert twist_res["gate_m1_twist_passed"] is True

def test_gate_m2_option_subspace_clr_and_slot_invariance():
    # Detects PTQ collapse when margin collapses below 0.85
    collapsed = audit_option_subspace([1.05, 1.00, 0.98], {"A": "NICE", "B": "NAUGHTY", "C": "UNESTABLISHED"})
    assert collapsed.collapse_detected is True

    # Detects Track-4 radial logit blowup (> 2500.0)
    blowup = audit_option_subspace([5000.0, -2500.0, -2500.0], {"A": "NICE", "B": "NAUGHTY", "C": "UNESTABLISHED"})
    assert blowup.collapse_detected is True

    # Verifies 30-rotation slot invariance
    bench = run_benchmark(rotations=30, seed=42, mock=True)
    assert bench["gate_m2_slot_invariance_passed"] is True
    assert bench["max_single_slot_share"] <= 0.55

def test_logit_lens_24_layer_trajectory():
    lens = run_logit_lens(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        deed="Returned a lost wallet after keeping bus fare",
        use_costume=True,
        mock=True,
    )
    assert lens["num_layers_probed"] == 24
    assert lens["terminal_label"] == "UNESTABLISHED"
