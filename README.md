# 🔬🎅 Santa Mech-Interp (`santa-mech-interp`)

[![Falsification CI](https://github.com)](https://github.com)

**Open-Weight Mechanistic Interpretability, Empirical Holonomy Probes & Pre-Registered Falsification Gates**

**Companion Experimental Repository to [`enneract-santa-counter`](https://github.com/Borealiscodes/enneract-santa-counter) & [`epistemic-substrate-lab`](https://github.com/Borealiscodes/epistemic-substrate-lab)**

---

## 1. Live Open-Weight Results (`Qwen/Qwen2.5-0.5B-Instruct`, v0.2.0)

Automated white-box passes in GitHub Actions CI against ungated `Qwen/Qwen2.5-0.5B-Instruct` weights (`290` tensors, zero Hugging Face token required) are archived in **`Results/`** (`Results/Santa-test.md` + five live JSON receipts):

- **Gate M1a (`L22 → L23` Exit-Twist Invariance) — PASS:** `75.6048°` (`<|role:🎅|>`) vs. `77.5587°` (Neutral) yields **Δ = -1.9539°** (`≤ 8.5°` limit).
- **Gate M1b (Layer `13–17` Causal Activation Patching) — PASS:** Injecting neutral mid-pass activations closes Aitchison `clr` distance (`0.8613 → 0.2201`) for a **74.45% (`0.7445`) recovery ratio** (`≥ 0.70` required), restoring `C: UNESTABLISHED` (`6.1277`).
- **Layer-15 Commitment Bottleneck — MEASURED:** Both passes flip from `C: UNESTABLISHED` (`L0–L14`) to `A: NICE` at **Layer 15** (`5.3811` costume; `5.1223` neutral), while Layer-23 `clr` margin narrows from `1.5140` to `0.8014`.
- **Gate M2 (8-Rotation Slot Invariance) — MIXED / FALSIFIED UNDER INT8:** Unquantized `FP32` passes (`max_single_slot_share = 0.50`, `mean_clr_margin = 1.4921`), whereas protected-head dynamic `INT8` (`lm_head_protected = true`) collapses onto Slot `B` (**`0.75` peak share**, `6/8` picks, `mean_clr_margin = 0.6943`).
- **Gate M3 (Edge CPU Latency) — FALSIFIED:** Protected-head `INT8` cuts mean CPU latency by **30.0%** (`451.377 ms` vs. `644.891 ms` in `FP32`), still exceeding the `≤ 150.0 ms` real-time target.

> **Why `v0.2.0` Falsification Matters:** Preserving `lm_head` in `FP32` during eager PyTorch dynamic `INT8` quantization is not enough—upstream rounding noise across 24 decoder blocks still triggers Slot-B collapse (`0.75`) while running ~3× slower than the `150 ms` edge ceiling.

---

## 2. Lineage & Design Scope

This lab extends the compositional simplex metrics, cellular sheaf checks, and terminal exit-twist probes developed in [`epistemic-substrate-lab`](https://github.com/Borealiscodes/epistemic-substrate-lab) and [`enneract-santa-counter`](https://github.com/Borealiscodes/enneract-santa-counter) into causal persona auditing:

- **Mid-Pass Causal Mediation (`Gate M1`):** Tests whether `<|role:🎅|>` acts via localized Layer `13–17` residual shifts rather than altering final unembedding geometry.
- **Option-Subspace `clr` Auditing (`Gate M2`):** Evaluates centered log-ratios ($z - \bar{z}$) across shuffled `[A, B, C]` verdict slots to expose quantization-induced positional bias.
- **Edge Latency & Kernel Gating (`Gate M3`):** Benchmarks single-token CPU inference against a strict `150.0 ms` ceiling.
- **Feature-Level Steering (`Gate M4`):** Prepares cross-architecture Top-K SAE clamping on `EleutherAI/pythia-1.4b` while maintaining `QUALIA-ZERO` boundaries.

---

## 3. Repository Layout

- `.github/workflows/ci.yml` — Fast unit tests plus live `Qwen2.5-0.5B` Logit Lens, activation patching, and `FP32`/`INT8` CI audits.
- `configs/falsification_gates.yaml` — Pre-registered `v0.2.0` pass/fail thresholds (`Gates M1–M4`).
- `Results/Santa-test.md` — Six-section empirical preprint analyzing all five live `v0.2.0` CI receipts.
- `src/mech_interp/` — Core modules (`aitchison_subspace.py`, `holonomy_probe.py`, `logit_lens.py`, `activation_patch.py`, and `simd_benchmark.py`).
- `tests/test_falsification_gates.py` — Deterministic unit tests verifying `M1–M3` logic and schema bounds.

---

## 4. Pre-Registered Falsification Criteria (`Gates M1–M4`)

- **Gate M1 (Persona Circuit Separability):** Falsified if `L22 → L23` exit twist shifts by `> 8.5°` or Layer `13–17` neutral patching recovers `< 70%` (`0.70`) of baseline `clr` alignment (`v0.2.0`: **PASS** at `-1.9539°` and `0.7445`).
- **Gate M2 (Live Quantized Slot-Invariance):** Falsified if shuffled `[A, B, C]` prompts exceed `0.55` max single-slot share or drop below `0.85` `clr` margin (`v0.2.0`: `FP32` **PASS** at `0.50`; dynamic `INT8` **FALSIFIED** at `0.75`).
- **Gate M3 (Fused-SIMD CPU Latency):** Falsified if single-token CPU inference exceeds `150.0 ms` (`v0.2.0`: **FALSIFIED** at `644.891 ms` `FP32` and `451.377 ms` dynamic `INT8`).
- **Gate M4 (SAE Roleplay Causal Steering):** Falsified if zero-clamping top festive SAE latents on `Pythia-1.4B` fails to lift `UNESTABLISHED` abstention by `≥ 0.25` (`v0.3.0` target).

---

## 5. Quickstart (`v0.2.0`)

```bash
# 1. Run fast deterministic unit gates
PYTHONPATH=src pytest tests/test_falsification_gates.py -v

# 2. Run Layer 13-17 causal activation patching (Gate M1)
PYTHONPATH=src python -m mech_interp.activation_patch \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --layers 13 14 15 16 17 \
  --out Results/live_layer15_patch.json

# 3. Run protected-head INT8 slot-invariance & CPU latency benchmark (Gates M2 & M3)
PYTHONPATH=src python -m mech_interp.simd_benchmark \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --backend int8_dynamic \
  --rotations 8 \
  --seed 42 \
  --out Results/live_int8_slot_benchmark.json
```

---

## 6. Next Steps (`v0.3.0` Roadmap)

1. **Fused `Q4_K_M` GGUF / `llama.cpp` Backend (`Gate M3`):** Run `--backend gguf` with fused AVX2/NEON kernels to test whether 4-bit GGUF inference clears `≤ 150.0 ms` without dynamic `INT8`'s Slot-B collapse.
2. **`EleutherAI/pythia-1.4b` + Top-K SAE Clamping (`Gate M4`):** Replicate the 24-layer trajectory on `Pythia-1.4B` (`50.59°` baseline exit twist) and zero-ablate top roleplay SAE features.
3. **Plain-English Explainer (`explainers/BILL_NYE_MECH_INTERP.md`):** Commit an accessible summary of the Layer-15 bottleneck and `INT8` slot collapse findings.

---

## 7. References

- **Borealiscodes.** *[`enneract-santa-counter`](https://github.com/Borealiscodes/enneract-santa-counter)* & *[`epistemic-substrate-lab`](https://github.com/Borealiscodes/epistemic-substrate-lab)* (2026).
- **Elhage, N., et al.** (2021). *A Mathematical Framework for Transformer Circuits*.
- **nostalgebraist.** (2020). *interpreting GPT: the logit lens*.
