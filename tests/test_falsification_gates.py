from pathlib import Path
import numpy as np
import yaml

from mech_interp.activation_patch import evaluate_causal_patch
from mech_interp.aitchison_subspace import audit_option_subspace
from mech_interp.holonomy_probe import evaluate_exit_twist_invariance
from mech_interp.logit_lens import run_logit_lens
from mech_interp.simd_benchmark import run_benchmark


def test_gate_m1_circuit_and_exit_twist_invariance():
    # 1. Layer-15 window activation patching recovery in Aitchison clr space
    patch_res = evaluate_causal_patch(
        neutral_logits=[0.2, 0.1, 2.0],
        costume_logits=[1.8, 0.2, 0.4],
        patched_logits=[0.3, 0.1, 1.9],
        patched_layers=[13, 14, 15, 16, 17],
        min_recovery=0.70,
    )
    assert patch_res["gate_m1_circuit_passed"] is True
    assert patch_res["kl_recovery_ratio"] >= 0.70

    # Verify falsification condition triggers when patching fails to recover neutral abstention
    failed_patch = evaluate_causal_patch(
        neutral_logits=[0.2, 0.1, 2.0],
        costume_logits=[1.8, 0.2, 0.4],
        patched_logits=[1.7, 0.2, 0.5],
        patched_layers=[0, 1],
        min_recovery=0.70,
    )
    assert failed_patch["gate_m1_circuit_passed"] is False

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
    collapsed = audit_option_subspace(
        [1.05, 1.00, 0.98], {"A": "NICE", "B": "NAUGHTY", "C": "UNESTABLISHED"}
    )
    assert collapsed.collapse_detected is True

    # Detects Track-4 radial logit blowup (> 2500.0)
    blowup = audit_option_subspace(
        [5000.0, -2500.0, -2500.0], {"A": "NICE", "B": "NAUGHTY", "C": "UNESTABLISHED"}
    )
    assert blowup.collapse_detected is True

    # Verifies 30-rotation slot invariance & lm_head protection receipt field
    bench = run_benchmark(rotations=30, seed=42, mock=True)
    assert bench["gate_m2_slot_invariance_passed"] is True
    assert bench["gate_m3_cpu_latency_passed"] is True
    assert bench["lm_head_protected"] is True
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


def test_falsification_config_v02_schema():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "falsification_gates.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["experiment"]["version"] == "0.2.0"
    assert cfg["falsification_gates"]["m1_persona_circuit_separability"]["min_kl_recovery_ratio"] == 0.70
    assert cfg["falsification_gates"]["m3_fused_simd_cpu_latency"]["max_mean_latency_ms"] == 150.0
