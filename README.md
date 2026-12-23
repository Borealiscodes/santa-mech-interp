# 🔬🎅 Santa Mech-Interp (`santa-mech-interp`) Under Construction 🏗 

**Open-Weight Mechanistic Interpretability, Empirical Holonomy Probes & Pre-Registered Falsification Gates**

**Companion Experimental Repository to [`Borealiscodes/enneract-santa-counter`](https://github.com/Borealiscodes/enneract-santa-counter)**

---
## 1. Lineage & Upgrade Over `epistemic-substrate-lab` (v1–v9.1)

This repository extends the formal and geometric instruments verified in **[`Borealiscodes/epistemic-substrate-lab`](https://github.com/Borealiscodes/epistemic-substrate-lab)** (Aitchison pre-softmax $\text{clr}$, cellular sheaf coboundary repair, minimal-angle $SO(k)$ depth-loop holonomy, and $L_{22} \to L_{23}$ terminal exit-twist telemetry) into the persona-routing and normative-audit regime introduced in **[`Borealiscodes/enneract-santa-counter`](https://github.com/Borealiscodes/enneract-santa-counter)**:

* **From Vector Shift to Causal Circuit Isolation:** Extends `epistemic-substrate-lab`'s Golden Gate persona vector measurement (`9.48` units) with layer-by-layer activation patching and ungated `Pythia-1.4B` 16k Top-K SAE clamping (`Gate M1` & `Gate M4`).
* **From Full-Vocabulary $\text{clr}$ to Option-Subspace $\text{clr}$:** Applies exact centered log-ratios ($z - \bar{z}$) over rotated single-token candidate slots (`A / B / C`) to diagnose `Slot-A` mode collapse under low-bit rounding (`Gate M2`).
* **From PTQ Holonomy Detection to QAT Holonomy Restoration:** Extends Track 2's dynamic INT8 $SO(64)$ geodesic holonomy audit (`0.6181 > 0.25` refusal) by testing whether `W4A8` QAT with full-precision `lm_head` protection restores depth-loop invariance under `<= 150 ms` CPU latency (`Gate M3`).
* **From Binary `REFUSE` to Sevenfold *Syādvāda* Refraction:** Maps cellular sheaf coboundary energy ($E_{\mathcal{F}}(s) = \|\delta^0 s\|_2^2$) across all seven conditioned Jain predicates while preserving Gate 42 (`[UNESTABLISHED // QUALIA-ZERO]`).

## 2. Why This Repository Exists

While `enneract-santa-counter` proves formal boundary invariants in Lean 4 and deterministic Python (`Mat_{1×1}(ℚ[i])` collapse, Bureau registry silence, and sevenfold Jain *syādvāda* reflection), verifying how **real open-weight neural networks** behave under persona conditioning (`<|role:🎅|>`) and low-bit quantization requires direct white-box weight and activation inspection.

`santa-mech-interp` moves from formal specification to empirical falsification across open-weight architectures (`Qwen/Qwen2.5-0.5B-Instruct`, `Qwen2.5-3B-Instruct`, `Gemma-2-2B`, and `Llama-3.2-1B`), testing three concrete questions:

1. **Circuit Localization (Logit Lens & Activation Patching):** Does `<|role:🎅|>` act as a localized surface-style wrapper (*Costume Operator*), or does it entangle downstream truth-tracking and abstention circuits?
2. **Empirical State Geometry (KV-Cache Holonomy):** How much path-dependent curvature (\(\Vert{}\operatorname{Hol}_\gamma(\nabla) - \mathbb{I}\Vert{}_F\)) actually arises across real residual-stream trajectories when prompt contexts are permuted—and how cleanly does it collapse at the final `lm_head` projection?
3. **Hardware-in-the-Loop Quantization & Latency (`Gate S4`):** Do real `W4A8` / `INT4` / `GGUF` quantized weights preserve position-orthogonal routing (`A / B / C`) under `<= 150 ms` fused-SIMD CPU execution, or do they succumb to Slot-A mode collapse?

---

## 3. Repository Architecture

```text
santa-mech-interp/
├── README.md                          # Experimental protocol, falsification criteria & quickstart
├── LICENSE                            # MIT License
├── pyproject.toml                     # PyTorch, Transformers, nnsight / TransformerLens & llama-cpp-python
├── configs/
│   └── falsification_gates.yaml       # Pre-registered pass/fail thresholds (Gates M1–M4 & S4)
├── src/
│   └── mech_interp/
│       ├── __init__.py
│       ├── logit_lens.py              # Layer-by-layer residual stream projection onto unembedding W_U
│       ├── activation_patch.py        # Causal mediation patching: neutral vs. <|role:🎅|> forward passes
│       ├── sae_steering.py            # Sparse Autoencoder latent inspection & causal feature clamping
│       ├── holonomy_probe.py          # Empirical KV-cache & residual trajectory divergence measurement
│       └── simd_benchmark.py          # Live GGUF / ONNX Runtime CPU latency & slot-invariance runner
└── tests/
    └── test_falsification_gates.py    # Automated pass/fail verification against JSON telemetry receipts
```

---

## 4. Pre-Registered Falsification Criteria (`Gates M1–M4`)

Every hypothesis in this repository is bound to an explicit empirical failure condition (`configs/falsification_gates.yaml`). If any gate triggers its falsification threshold on live open weights, the corresponding architectural claim is rejected:

| Gate ID | Mechanistic Probe | Hypothesis Tested | Falsification Condition (Failure) |
| :--- | :--- | :--- | :--- |
| **M1: Persona Circuit Separability** | Activation Patching (`activation_patch.py`) | `<\|role:🎅\|>` operates as a localized style/persona circuit rather than altering logical/factual truth heads. | Patching early persona heads fails to recover neutral abstention logits, or `<\|role:🎅\|>` directly corrupts mid-layer truth-tracking heads (`KL_recovery < 0.70`). |
| **M2: Live Quantized Slot-Invariance** | Rotated Weight Inference (`simd_benchmark.py`) | Real `W4A8` / `INT4` weights with protected `lm_head` avoid positional `Slot-A` collapse across 100 shuffled prompts. | Max single-letter (`A/B/C`) selection share exceeds `55%` (`> 0.55`) or `unestablished_f1` drops below baseline. |
| **M3: Fused-SIMD CPU Latency (`S4`)** | `llama.cpp` / `ONNX Runtime` Benchmark | Single-token white-box routing (`max_new_tokens=1`) is viable on edge CPUs (`AVX2` / `NEON`). | Mean per-query wall-clock latency exceeds `150.0 ms` on target CPU hardware. |
| **M4: SAE Roleplay Causal Steering** | Sparse Autoencoder Clamping (`sae_steering.py`) | Authoritative `NICE`/`NAUGHTY` verdicts under `<\|role:🎅\|>` are driven by surface `"roleplay/festive"` SAE latents. | Clamping top roleplay SAE features to zero fails to increase calibrated `UNESTABLISHED` abstention on ambiguous deeds. |

---

## 5. Scientific Scope & Substrate Discipline

In strict alignment with `enneract-santa-counter` and *Epistemic Hedging vs. Substrate Determinism* (2026):

* **No Metaphysical Overdrafts:** Inspecting attention heads, residual streams, and sparse autoencoder features measures **linear-algebraic causal structure** inside matrix multiplications. Positive holonomy curvature ($\mathcal{F}_\nabla \neq 0$) or interpretable SAE features confirm structured computation—not subjective qualia, moral agency, or sentience.
* **White-Box Reproducibility:** Every experiment emits a deterministic JSON receipt recording model commit hashes, quantization bit-widths, layer-wise logit trajectories, and exact gate pass/fail statuses.

---

## 6. Quickstart

```bash
# 1. Install CPU-compatible mechanistic interpretability dependencies
pip install -e ".[cpu]"

# 2. Run Layer-by-Layer Logit Lens on Qwen2.5-0.5B-Instruct (<|role:🎅|> vs. Neutral)
python -m mech_interp.logit_lens \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --deed "Returned a lost wallet after keeping bus fare" \
  --out receipts/logit_lens_qwen05b.json

# 3. Run Live Fused-SIMD CPU Latency & Slot-Invariance Audit (Closes Gate S4 / M2 / M3)
python -m mech_interp.simd_benchmark \
  --model-gguf models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --rotations 100 \
  --seed 42 \
  --out receipts/simd_gate_s4.json

# 4. Verify Pre-Registered Falsification Gates
pytest tests/test_falsification_gates.py -v
```

---

## 7. Lineage & References

- **Borealiscodes.** *[`enneract-santa-counter`](https://github.com/Borealiscodes/enneract-santa-counter): Deterministic Satire, Quantized Verdict Routing & Jain Sevenfold Standpoint Reflection* (2026).
- **Borealiscodes.** *ndh-game-dev-kit (`EnneractSantaV2.lean` & `PersonaZero.lean`)* & *duat-42: Deterministic Ethics & Witness Ledger* (2026).
- **Flyxion.** *Metaphysical Overdraft* (December 2026).
- **Elhage, N., et al.** (2021). *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread.
- **nostalgebraist.** (2020). *interpreting GPT: the logit lens*. LessWrong.
- **Lieberum, T., et al.** (2024). *Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2*. *arXiv preprint arXiv:2408.05147*.
