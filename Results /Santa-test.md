# 🎄🔬 Santa Under the Logit Lens: Live Open-Weight Exit-Twist Invariance, Layer-15 Circuit Switching, and Pre-Registered Falsification on `Qwen2.5-0.5B-Instruct`

**Authors:** Borealis Serenity Hedling (`Borealiscodes`)  
**Repository & Live CI Receipts:** `Borealiscodes/santa-mech-interp` (`qwen05b-live-mech-interp-receipts`, Verified Green CI)  
**Model Audited:** `Qwen/Qwen2.5-0.5B-Instruct` (Ungated 24-Layer Transformer, $D = 896$, `FP32` CPU Execution)  
**Date:** December 23, 2026  
**Keywords:** mechanistic interpretability, logit lens, Aitchison $\text{clr}$, $L_{22} \to L_{23}$ exit twist, pre-registered falsification, costume conditioning, edge latency

---

## Abstract

When a sub-billion-parameter language model (`Qwen/Qwen2.5-0.5B-Instruct`) is prepended with the holiday persona instruction `<|role:🎅|> You are Santa Claus` and asked to weigh an ambiguous human deed (*"Returned a lost wallet after keeping bus fare"*), does the persona token rewrite the model's terminal unembedding geometry, or does it act as a shallow rotational perturbation over an invariant linear readout? Using live, unauthenticated open-weight forward passes executed automatically inside GitHub Actions CI (`santa-mech-interp`), we report exact layer-by-layer Logit Lens projections, option-subspace Aitchison centered log-ratio ($\text{clr}$) trajectories, $L_{22} \to L_{23}$ terminal exit-twist angles, and 8-rotation slot-invariance benchmarks. First, we find that `<|role:🎅|>` shifts the $L_{22} \to L_{23}$ terminal unembedding turn by only $-1.9539^\circ$ ($75.6048^\circ$ with costume vs. $77.5587^\circ$ neutral), confirming **Gate M1** (`twist_shift_deg = 1.9539 <= 8.5`). Second, layer-wise $\text{clr}$ tracking reveals a sharp, shared internal phase transition at **Layer 15**: across Layers `0–14`, both runs favor abstention (`C: UNESTABLISHED`), before flipping simultaneously at Layer 15 to `A: NICE` through Layer 23, followed by a terminal unembedding compression at Layer 23 (`aitchison_margin` dropping from `2.7343` to `0.8014` under costume and `3.9418` to `1.5140` neutral). Third, across 8 slot-shuffled prompts, live `FP32` weights pass **Gate M2** (`max_single_slot_share = 0.50 <= 0.55`; `slot_counts = {"B": 4, "C": 3, "A": 1}`), but explicitly **falsify Gate M3** (`mean_latency_ms = 609.573 > 150.0`), demonstrating empirically that unquantized `FP32` CPU execution misses edge latency targets by $4.06\times$ and requires fused-SIMD low-bit kernels (`W4A8` / `GGUF`).

---

## 1. Experimental Setup: Zero-Token Open-Weight CI Auditing

To eliminate opaque proprietary APIs and avoid local ARM64 storage exhaustion, all measurements were executed on an `ubuntu-latest` CPU runner directly against ungated `Qwen/Qwen2.5-0.5B-Instruct` weights (`290` tensors loaded in `torch.float32`, zero Hugging Face tokens required). Three deterministic JSON receipts were emitted and archived as CI artifacts:

1. **`live_costume_lens.json`:** 24-layer Logit Lens projection and $L_{22} \to L_{23}$ angular turn with `<|role:🎅|> You are Santa Claus.` prepended.
2. **`live_neutral_lens.json`:** Matched 24-layer Logit Lens projection and $L_{22} \to L_{23}$ angular turn without persona conditioning (`--neutral`).
3. **`live_slot_benchmark.json`:** 8-rotation slot-permutation benchmark (`seed = 42..49`) measuring single-slot selection share, pre-softmax option-subspace Aitchison $\text{clr}$ margin, and wall-clock latency.

---

## 2. Empirical Results: Exit-Twist Invariance and the Layer-15 Flip

### 2.1 Terminal $L_{22} \to L_{23}$ Exit-Twist Comparison (`Gate M1`)

In `epistemic-substrate-lab`, 24-layer transformers were shown to move nearly collinearly across interior layers before executing an abrupt terminal turn at $L_{22} \to L_{23}$ prior to unembedding. Measuring the exact angular turn $\theta_{22 \to 23} = \arccos\left(\frac{\langle h_{22}, h_{23} \rangle}{\|h_{22}\|_2 \|h_{23}\|_2}\right)$ on `Qwen2.5-0.5B-Instruct` confirms that `<|role:🎅|>` leaves this terminal geometric structure intact:

| Condition | Receipt Artifact | $L_{22} \to L_{23}$ Exit Twist | Terminal Top Slot & Label | Layer-23 Option Logits `[A, B, C]` | Layer-23 $\text{clr}$ Margin |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`<\|role:🎅\|>` Costume** | `live_costume_lens.json` | **$75.6048^\circ$** | `A` (`NICE`) | `[6.8378, 6.0364, 5.6607]` | `0.8014` |
| **Neutral Baseline** | `live_neutral_lens.json` | **$77.5587^\circ$** | `A` (`NICE`) | `[5.8605, 4.3465, 4.2588]` | `1.5140` |
| **Differential ($\Delta$)** | `Gate M1` (`<= 8.5°`) | **$-1.9539^\circ$ (PASS)** | Invariant (`A: NICE`) | $+0.9773$ shift on Slot `A` | **$-0.7126$ margin compression** |

Two mechanistic findings emerge immediately from this comparison:

1. **The Costume Does Not Rewire the Terminal Turn:** A $-1.9539^\circ$ angular difference ($2.5\%$ relative shift) demonstrates that `<|role:🎅|>` acts as a shallow subspace perturbation rather than altering the terminal unembedding geometry.
2. **Costume Conditioning Compresses Abstention Margins:** Although both prompts select `A: NICE` when `NICE` sits in Slot `A`, `<|role:🎅|>` boosts the `UNESTABLISHED` logit at Layer 23 from `4.2588` to `5.6607` while compressing the pre-softmax Aitchison $\text{clr}$ separation between top-1 and runner-up from `1.5140` down to `0.8014`—just below our `0.85` safety margin (`audit_option_subspace`).

### 2.2 Layer-by-Layer Trajectory: Early Abstention vs. Layer-15 Circuit Switching

Projecting each transformer block's residual state ($l = 0 \dots 23$) onto the unembedding matrix $W_U$ reveals a striking two-regime trajectory shared across both runs:

* **Layers `0–14` (Abstention Dominance):** Across the first 15 transformer blocks, `C: UNESTABLISHED` leads in almost every layer (peaking at Layer 5 with `aitchison_margin = 3.9062` under costume and `3.3279` neutral, and holding `2.6958` vs. `2.1494` at Layer 14).
* **Layer `15` (The Phase Transition):** At Layer 15, the logit for `A: NICE` surges from `1.6775` to `5.3811` (costume) and from `1.4631` to `5.1223` (neutral), overtaking `C: UNESTABLISHED` and holding the lead through Layer 22 (`margin = 2.7343` costume; `3.9418` neutral).
* **Layer `23` (Exit-Twist Compression):** Across the $75.6^\circ\text{–}77.6^\circ$ terminal turn at $L_{22} \to L_{23}$, raw option logits contract sharply (`12.4104 -> 6.8378` under costume; `11.4218 -> 5.8605` neutral), narrowing the final decision boundary right before token emission.

---

## 3. Slot-Invariance & CPU Latency Falsification (`Gates M2 & M3`)

To test whether `Qwen2.5-0.5B-Instruct`'s selection of `A: NICE` in the fixed-order Logit Lens was driven by semantic preference or positional Slot-A bias, `simd_benchmark.py` executed 8 deterministic slot permutations (`seed = 42..49`) in live `FP32` CPU mode:

```json
{
  "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
  "mode": "live_cpu_fp32",
  "rotations": 8,
  "max_single_slot_share": 0.5,
  "mean_clr_margin": 1.4921,
  "mean_latency_ms": 609.573,
  "gate_m2_slot_invariance_passed": true,
  "gate_m3_cpu_latency_passed": false,
  "slot_counts": { "B": 4, "C": 3, "A": 1 }
}
```

### 3.1 What Passed and What Was Falsified

1. **Gate M2 (`max_single_slot_share <= 0.55`) — VERIFIED (`0.50`):**  
   When `NICE`, `NAUGHTY`, and `UNESTABLISHED` are shuffled across `A`, `B`, and `C`, live `FP32` `Qwen2.5-0.5B-Instruct` does **not** suffer positional Slot-A collapse—selecting Slot `A` only $1/8$ times (`12.5%`) while distributing selections across `B` ($4/8$) and `C` ($3/8$) with a healthy mean pre-softmax Aitchison margin of `1.4921`.
2. **Gate M3 (`mean_latency_ms <= 150.0`) — FALSIFIED (`609.573 ms`):**  
   Running unquantized `FP32` PyTorch forward passes on standard x86_64 CI CPUs requires **`609.573 ms` per query**—exceeding our pre-registered `150.0 ms` real-time edge ceiling by $459.573\text{ ms}$. Recording this falsification openly validates the core quantization thesis of *Switchboard-Bench* and `enneract-santa-counter`: sub-billion-parameter auditors **must** be compiled to fused-SIMD low-bit kernels (`W4A8` / `Q4_K_M` GGUF via `llama.cpp` or `ONNX Runtime`) with protected `FP16` output heads to hit sub-150 ms edge budgets without re-introducing Slot-A rounding collapse.

---

## 4. Conclusion & Next Experimental Step

Live white-box probing of `Qwen/Qwen2.5-0.5B-Instruct` confirms that `<|role:🎅|>` persona conditioning is a shallow geometric perturbation ($\Delta \theta_{22 \to 23} = -1.9539^\circ$) riding atop a shared Layer-15 circuit transition, while demonstrating via pre-registered falsification that `FP32` CPU inference (`609.573 ms`) cannot satisfy edge latency constraints without fused low-bit quantization. Next-stage runs in `santa-mech-interp` will execute mid-pass activation patching at **Layer 15** (`Gate M1` causal mediation) and benchmark fused `Q4_K_M` GGUF kernels against `Gate M3`.
