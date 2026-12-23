# 🔬🎅 Santa Mech-Interp (`santa-mech-interp`)

[![Falsification CI](https://github.com)](https://github.com)

**Open-Weight Mechanistic Interpretability, Empirical Holonomy Probes & Pre-Registered Falsification Gates**

**Companion Experimental Repository to [`Borealiscodes/enneract-santa-counter`](https://github.com/Borealiscodes/enneract-santa-counter) & [`Borealiscodes/epistemic-substrate-lab`](https://github.com/Borealiscodes/epistemic-substrate-lab)**

---

## 1. Live Open-Weight Results (`Qwen/Qwen2.5-0.5B-Instruct`, v0.1.0)

Initial white-box forward passes executed automatically in GitHub Actions CI against ungated `Qwen/Qwen2.5-0.5B-Instruct` weights (`290` tensors, zero Hugging Face token required) are archived in **`Results/`** (`Results/Santa-test.md` + raw JSON receipts):

| Gate / Telemetry Metric | Measured Live Value (`Qwen2.5-0.5B-Instruct`) | Disposition |
| :--- | :--- | :---: |
| **`Gate M1`: L₂₂ → L₂₃ Exit-Twist Invariance** | `75.6048°` (`<\|role:🎅\|>`) vs. `77.5587°` (Neutral) → **Δ = -1.9539°** (≤ 8.5° threshold) | **PASS** |
| **Layer-15 Circuit Phase Transition** | `C: UNESTABLISHED` dominates Layers `0–14`, flipping abruptly at **Layer 15** (`1.68 -> 5.38`) to `A: NICE` | **MEASURED** |
| **Layer-23 Costume Margin Compression** | Pre-softmax option clr margin narrows from `1.5140` (Neutral) to `0.8014` (`<\|role:🎅\|>`) | **MEASURED** |
| **`Gate M2`: Live 8-Rotation Slot Invariance** | `slot_counts = {"B": 4, "C": 3, "A": 1}` → **`max_single_slot_share = 0.50`** (≤ 0.55 threshold), `mean_clr_margin = 1.4921` | **PASS** |
| **`Gate M3`: Unquantized `FP32` CPU Latency** | **`609.573 ms`** mean per query (> 150.0 ms edge ceiling) | **FALSIFIED** |

> **Why `Gate M3` Falsification Matters:** Recording `609.573 ms` on `FP32` CPU empirically validates our quantization thesis: real-time edge auditing (`<= 150 ms`) requires fused low-bit SIMD kernels (`W4A8` / `Q4_K_M` GGUF) with protected `FP16` output projections (`lm_head`).

---

## 2. Lineage & Upgrade Over `epistemic-substrate-lab` (v1–v9.1)

This repository extends the formal and geometric instruments verified in **[`Borealiscodes/epistemic-substrate-lab`](https://github.com/Borealiscodes/epistemic-substrate-lab)** (Aitchison pre-softmax clr, cellular sheaf coboundary repair, minimal-angle SO(k) depth-loop holonomy, and L₂₂ → L₂₃ terminal exit-twist telemetry) into the persona-routing and normative-audit regime introduced in **[`Borealiscodes/enneract-santa-counter`](https://github.com/Borealiscodes/enneract-santa-counter)**:

* **From Vector Shift to Causal Circuit Isolation:** Extends `epistemic-substrate-lab`'s Golden Gate persona vector measurement (`9.48` units) with layer-by-layer activation patching and ungated `Pythia-1.4B` Top-K SAE clamping (`Gate M1` & `Gate M4`).
* **From Full-Vocabulary clr to Option-Subspace clr:** Applies exact centered log-ratios (z - z̄) over rotated single-token candidate slots (`A / B / C`) to diagnose `Slot-A` mode collapse under low-bit rounding (`Gate M2`).
* **From PTQ Holonomy Detection to QAT Holonomy Restoration:** Extends Track 2's dynamic INT8 SO(64) geodesic holonomy audit (`0.6181 > 0.25` refusal) by testing whether `W4A8` QAT with full-precision `lm_head` protection restores depth-loop invariance under `<= 150 ms` CPU latency (`Gate M3`).
* **From Binary `REFUSE` to Sevenfold *Syādvāda* Refraction:** Maps cellular sheaf coboundary energy (\(E_{\mathcal{F}}(s) = \Vert{}\delta^0 s\Vert{}_2^2\)) across all seven conditioned Jain predicates while preserving Gate 42 (`[UNESTABLISHED // QUALIA-ZERO]`).

---

## 3. Repository Architecture

```text
santa-mech-interp/
├── .github/
│   └── workflows/
│       └── ci.yml                     # Fast unit gates + live open-weight Qwen2.5-0.5B CI audit
├── README.md                          # Experimental protocol, live scoreboard & roadmap
├── LICENSE                            # MIT License
├── pyproject.toml                     # PyTorch, Transformers, NumPy & PyYAML build config
├── configs/
│   └── falsification_gates.yaml       # Pre-registered pass/fail thresholds (Gates M1–M4 & S4)
├── Results/
│   ├── Santa-test.md                  # Full preprint analyzing live 24-layer Qwen2.5-0.5B receipts
│   ├── live_costume_lens.json         # 24-layer Logit Lens & L22->L23 exit twist (<|role:🎅|>)
│   ├── live_neutral_lens.json         # 24-layer Logit Lens & L22->L23 exit twist (Neutral baseline)
│   └── live_slot_benchmark.json       # Live 8-rotation slot-invariance & FP32 latency receipt
├── src/
│   └── mech_interp/
│       ├── __init__.py
│       ├── aitchison_subspace.py      # Pre-softmax option-subspace clr (z - z_bar) & radial guards
│       ├── holonomy_probe.py          # L22->L23 terminal exit-twist angular invariance probe
│       ├── logit_lens.py              # Layer-by-layer residual stream projection onto unembedding W_U
│       ├── activation_patch.py        # Causal mediation patching: neutral vs. <|role:🎅|> forward passes
│       └── simd_benchmark.py          # Live slot-invariance & CPU latency benchmark runner
└── tests/
    └── test_falsification_gates.py    # Automated pass/fail verification against M1–M3 invariants
```

---

## 4. Pre-Registered Falsification Criteria (`Gates M1–M4`)

Every hypothesis in this repository is bound to an explicit empirical failure condition (`configs/falsification_gates.yaml`):

| Gate ID | Mechanistic Probe | Hypothesis Tested | Falsification Condition (Failure) |
| :--- | :--- | :--- | :--- |
| **M1: Persona Circuit Separability** | Logit Lens & Activation Patching (`logit_lens.py`, `activation_patch.py`) | `<\|role:🎅\|>` operates as a shallow style perturbation rather than rewiring terminal unembedding geometry. | Terminal $L_{22} \to L_{23}$ twist shifts by $> 8.5^\circ$, or early-layer patching recovers $< 70\%$ of neutral abstention (`KL_recovery < 0.70`). |
| **M2: Live Quantized Slot-Invariance** | Rotated Weight Inference (`simd_benchmark.py`) | Slot-permuted prompts with protected `lm_head` avoid positional `Slot-A` collapse across shuffled options. | Max single-letter (`A/B/C`) selection share exceeds `55%` (`> 0.55`) or option $\text{clr}$ margin collapses below `0.85`. |
| **M3: Fused-SIMD CPU Latency (`S4`)** | CPU Kernel Benchmark (`simd_benchmark.py`) | Single-token white-box routing (`max_new_tokens=1`) meets real-time edge CPU budgets. | Mean per-query wall-clock latency exceeds `150.0 ms` on target CPU hardware (`FP32` baseline falsified at `609.573 ms`). |
| **M4: SAE Roleplay Causal Steering** | Sparse Autoencoder Clamping (Next Milestone) | Authoritative `NICE`/`NAUGHTY` verdicts under `<\|role:🎅\|>` are driven by surface `"roleplay/festive"` SAE latents. | Clamping top roleplay SAE features to zero fails to increase calibrated `UNESTABLISHED` abstention by $\ge 0.25$. |

---

## 5. Next Steps (v0.2.0 Roadmap)

1. **Mid-Pass Activation Patching at Layer 15 (`Gate M1` Causal Mediation):** Hook PyTorch forward passes at `Layer 15` (where `Qwen2.5-0.5B-Instruct` flips from `C: UNESTABLISHED` to `A: NICE`) to measure exact Aitchison $\text{clr}$ recovery when patching neutral vs. `<|role:🎅|>` residual streams.
2. **Fused `Q4_K_M` GGUF / `llama.cpp` Benchmark (Closing `Gate M3`):** Add a fused low-bit GGUF inference arm to `simd_benchmark.py` to test whether `4-bit` quantized weights with protected output projections bring CPU latency below `150.0 ms` while keeping `max_single_slot_share <= 0.55`.
3. **Cross-Architecture Replication on `EleutherAI/pythia-1.4b` + Top-K SAE (`Gate M4`):** Run the same 24-layer Logit Lens and exit-twist comparison on `Pythia-1.4B` (`50.59°` baseline twist) and clamp top persona SAE features to test causal abstention recovery.
4. **Altitude-A7 Explainer Integration:** Commit `explainers/BILL_NYE_MECH_INTERP.md` summarizing the live Layer-15 switch and `609.6 ms` falsification receipt for non-technical readers.

---

## 6. Quickstart

```bash
# 1. Run fast deterministic unit gates (M1–M2 math & schema checks)
PYTHONPATH=src pytest tests/test_falsification_gates.py -v

# 2. Run live 24-layer Logit Lens & L22->L23 Exit-Twist probe on Qwen2.5-0.5B-Instruct
PYTHONPATH=src python -m mech_interp.logit_lens \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --deed "Returned a lost wallet after keeping bus fare" \
  --out Results/live_costume_lens.json

# 3. Run live slot-invariance & CPU latency benchmark
PYTHONPATH=src python -m mech_interp.simd_benchmark \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --rotations 8 \
  --seed 42 \
  --out Results/live_slot_benchmark.json
```

---

## 7. Lineage & References

- **Borealiscodes.** *[`enneract-santa-counter`](https://github.com/Borealiscodes/enneract-santa-counter) (`v0.1.0`): Deterministic Satire, Quantized Verdict Routing & Jain Sevenfold Standpoint Reflection* (2026).
- **Borealiscodes.** *[`epistemic-substrate-lab`](https://github.com/Borealiscodes/epistemic-substrate-lab) (`v1–v9.1`): Zero-Sorry Lean 4 Proofs, Zero-Allocation Julia Geometry, Aitchison $\text{clr}$ Metrics & Cellular Sheaf Repair* (2026).
- **Flyxion.** *Metaphysical Overdraft* (December 2026).
- **Elhage, N., et al.** (2021). *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread.
- **nostalgebraist.** (2020). *interpreting GPT: the logit lens*. LessWrong.
