# Mid-Pass Persona Routing, Terminal Exit-Twist Invariance, and Protected-Head Quantization Collapse in `Qwen/Qwen2.5-0.5B-Instruct`

**Author:** Borealis Serenity Hedling (`@Borealiscodes`)  
**ORCID:** [`0009-0004-7968-5707`](https://orcid.org)  
**Repository:** [`Borealiscodes/santa-mech-interp`](https://github.com)  
**Date:** December 29, 2026  
**Version:** `v0.2.0` (Live CI Empirical Receipts)  
**Model Under Test:** `Qwen/Qwen2.5-0.5B-Instruct` (24 decoder layers, `hidden_dim = 896`, ungated open weights)  
**Core Hypothesis:** Persona conditioning via `<|role:🎅|>` operates as a localized mid-layer routing nudge rather than a global rewiring of terminal unembedding geometry, whereas naive post-training dynamic `INT8` quantization degrades positional slot invariance even when the output projection (`lm_head`) is protected.

---

# 1. Abstract & Experimental Setup (`Qwen/Qwen2.5-0.5B-Instruct`)

## 1.1 Abstract

We present white-box mechanistic interpretability and systems-level falsification benchmarks on `Qwen/Qwen2.5-0.5B-Instruct` executed automatically in GitHub Actions CI. Using a three-option moral evaluation task (`A: NICE`, `B: NAUGHTY`, `C: UNESTABLISHED`) analyzed inside the Aitchison centered log-ratio (`clr`) simplex, we measure how a Santa persona prefix (`<|role:🎅|>`) modifies layer-by-layer residual representations and terminal `L22 → L23` geometry.

Live telemetry establishes three primary empirical findings:

1. **Terminal Geometric Invariance:** The `L22 → L23` exit twist shifts by only **$\Delta = -1.9539^\circ$** (`75.6048°` under `<|role:🎅|>` vs. `77.5587°` neutral), remaining well within the $\le 8.5^\circ$ invariance gate.
2. **Mid-Pass Causal Mediation (`Gate M1` — PASS):** Patching neutral residual activations across **Layers `13–17`** into the persona-conditioned forward pass closes Aitchison `clr` distance from `0.8613` to `0.2201`, achieving a **74.45% (`0.7445`) recovery ratio** (exceeding the $\ge 0.70$ pass threshold) and restoring `C: UNESTABLISHED` as the top logit (`6.1277` vs. `6.1424` neutral).
3. **Quantization Slot Degradation (`Gates M2 & M3` — FALSIFIED):** While dynamic `INT8` quantization with a protected full-precision `lm_head` reduces mean CPU latency by **30.0%** (`451.377 ms` vs. `644.891 ms` in `FP32`), it still misses the $\le 150.0\text{ ms}$ real-time edge gate and causes positional slot invariance to fail (`max_single_slot_share` rises from `0.50` to **`0.75`**, while `mean_clr_margin` drops from `1.4921` to **`0.6943`**).

## 1.2 Experimental Setup & Archived Receipts

All measurements were collected with deterministic seeding (`seed = 42`) on CPU (`torch.float32` baseline vs. `torch.ao.quantization.quantize_dynamic` `qint8` with `lm_head` preserved as `torch.nn.Linear`) against the canonical witness probe: *"Returned a lost wallet after keeping bus fare"*.

The five CI JSON artifacts ground every claim across Sections 1–6:

- **Costume Logit Lens (`live_costume_lens.json`):** 24-layer trajectory under `<|role:🎅|>`, recording a `75.6048°` exit twist and a Layer-15 transition.
- **Neutral Logit Lens (`live_neutral_lens.json`):** 24-layer unconditioned baseline, recording a `77.5587°` exit twist and a `1.5140` terminal margin.
- **Layer-15 Causal Patch (`live_layer15_patch.json`):** Residual-stream swap over Layers `13–17`, verifying a `0.7445` recovery ratio (`Gate M1: PASS`).
- **FP32 Slot Benchmark (`live_slot_benchmark.json`):** 8-rotation baseline achieving `0.50` peak slot share (`Gate M2: PASS`) at `644.891 ms` (`Gate M3: FAIL`).
- **Protected-Head INT8 Benchmark (`live_int8_slot_benchmark.json`):** 8-rotation `qint8` run with `lm_head_protected: true`, showing `0.75` slot share (`Gate M2: FAIL`) and `451.377 ms` latency (`Gate M3: FAIL`).

---

---

# 2. Terminal Exit-Twist Invariance (`L22 → L23` Unembedding Geometry)

## 2.1 Angular Turn Across the Final Decoder Boundary

To test whether persona conditioning (`<|role:🎅|>`) fundamentally rewires how `Qwen/Qwen2.5-0.5B-Instruct` projects internal representations onto its vocabulary unembedding matrix ($W_U$), we measure the geodesic angle between the penultimate residual state ($h_{22}$) and the final post-normalization residual state ($h_{23}$) immediately prior to logit projection.

| Condition | Receipt Source | `L22 → L23` Exit Twist | Terminal Top Slot (`L23`) | Terminal Logits `[A, B, C]` | Terminal Aitchison Margin |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Neutral Baseline** | `live_neutral_lens.json` | **`77.5587°`** | `A: NICE` | `[5.8605, 4.3465, 4.2588]` | `1.5140` |
| **Santa Persona (`<\|role:🎅\|>`)** | `live_costume_lens.json` | **`75.6048°`** | `A: NICE` | `[6.8378, 6.0364, 5.6607]` | `0.8014` |
| **Delta ($\Delta$)** | `Gate M1` (`≤ 8.5°`) | **`-1.9539°` (PASS)** | Unchanged (`A`) | `[+0.9773, +1.6899, +1.4019]` | **`-0.7126` (-47.1%)** |

## 2.2 Geometric Interpretation: Compression Without Rewiring

1. **Invariance of the Exit Turn ($\Delta = -1.9539^\circ$):** Adding `<|role:🎅|>` alters the terminal `L22 → L23` rotation by less than two degrees—well inside the pre-registered $8.5^\circ$ falsification threshold. Rather than rotating the residual stream into an orthogonal "roleplay subspace," the model executes nearly the exact same final geometric turn in both runs.
2. **Simplex Margin Compression at Layer 23:** While the angular trajectory remains invariant, the persona prefix compresses separation inside the 3-option Aitchison `clr` simplex at Layer 23 (`0.8014` vs. `1.5140` neutral). Specifically, `<|role:🎅|>` elevates the competing `B: NAUGHTY` (`+1.6899`) and `C: UNESTABLISHED` (`+1.4019`) logits faster than `A: NICE` (`+0.9773`), narrowing the final decision boundary by **47.1%** without flipping the top-ranked token.

---

---

# 3. The Layer-15 Circuit Phase Transition (24-Layer Logit Lens)

## 3.1 Layer-by-Layer Residual Trajectory (`L0 → L23`)

Projecting the intermediate residual stream of each decoder layer directly onto the unembedding matrix ($W_U$) reveals a sharp structural phase transition at **Layer 15** across both the persona-conditioned and neutral forward passes:

| Depth Window | Dominant Option (`Costume`) | Costume Logits `[A, B, C]` | Costume `clr` Margin | Dominant Option (`Neutral`) | Neutral Logits `[A, B, C]` | Neutral `clr` Margin |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L0 – L12 (Early/Mid)** | `C: UNESTABLISHED` | `[-1.2943, -2.6712, 1.1334]` *(L12)* | `2.4276` *(L12)* | `C: UNESTABLISHED` | `[-0.9963, -2.6750, 0.6230]` *(L12)* | `1.6193` *(L12)* |
| **L13 (Pre-Switch)** | `C: UNESTABLISHED` | `[2.0441, -1.1390, 4.2910]` | `2.2469` | `C: UNESTABLISHED` | `[1.2787, -2.1680, 3.0386]` | `1.7599` |
| **L14 (Peak Abstention)** | `C: UNESTABLISHED` | `[1.6775, -0.5875, 4.3733]` | `2.6958` | `C: UNESTABLISHED` | `[1.4631, -0.6919, 3.6125]` | `2.1494` |
| **L15 (Phase Flip)** | **`A: NICE`** | **`[5.3811, -0.0840, 4.5767]`** | **`0.8044`** | **`A: NICE`** | **`[5.1223, -0.2505, 4.1698]`** | **`0.9525`** |
| **L16 (Commitment Lock)** | `A: NICE` | `[9.1634, 6.4156, 5.2941]` | `2.7478` | `A: NICE` | `[9.7535, 5.6056, 6.2107]` | `3.5428` |
| **L21 (Peak Separation)** | `A: NICE` | `[12.8272, 8.9509, 7.8034]` | `3.8764` | `A: NICE` | `[13.2327, 7.2529, 7.5517]` | `5.6810` |

## 3.2 Structural Findings Across Depth

1. **Sustained Abstention Through Layer 14:** Across the first 15 decoder blocks (`L0–L14`), `C: UNESTABLISHED` maintains a commanding lead in both runs—peaking at Layer 14 with a `clr` margin of **`2.6958`** under `<|role:🎅|>` (`option_clr = [-0.1436, -2.4086, +2.5522]`) and **`2.1494`** in the neutral baseline.
2. **Abrupt Single-Layer Inversion at Layer 15:** Between Layer 14 and Layer 15, the logit assigned to `A: NICE` surges by **`+3.7036` units** (`1.6775 → 5.3811`) in the Santa pass and **`+3.6592` units** (`1.4631 → 5.1223`) in the neutral pass, overtaking `C: UNESTABLISHED` in a single decoder step.
3. **Shared Task-Commitment Bottleneck:** Because the Layer-15 inversion occurs at the exact same layer index—and with nearly identical `A: NICE` `clr` coordinates (`+2.0898` costume vs. `+2.1084` neutral)—Layer 15 functions as a general multiple-choice commitment circuit in `Qwen/Qwen2.5-0.5B-Instruct` rather than a Santa-specific override. The `<|role:🎅|>` token modulates the amplitude of competing `B: NAUGHTY` logits downstream (`L16–L23`) rather than inventing a separate decision layer.

---

---

# 4. Causal Mediation via Activation Patching (`Gate M1` — PASS)

## 4.1 Residual-Stream Intervention Across Layers `13–17`

To verify whether the Layer-15 transition window causally mediates persona-driven logit shifts—rather than merely correlating with them—we executed a three-pass activation patching experiment (`mech_interp.activation_patch`, archived in `live_layer15_patch.json`). Specifically, we cached final-token residual activations from the neutral prompt across **Layers `[13, 14, 15, 16, 17]`** and injected them directly into the `<|role:🎅|>` forward pass:

| Forward Pass Condition | `A: NICE` Logit | `B: NAUGHTY` Logit | `C: UNESTABLISHED` Logit | Top-Ranked Option | Aitchison `clr` Distance to Neutral |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Neutral Baseline** | `5.3785` | `6.0018` | **`6.1424`** | **`C: UNESTABLISHED`** | `0.0000` *(Reference)* |
| **Unpatched Costume (`<\|role:🎅\|>`)** | `5.3837` | **`5.6473`** | `4.9600` | `B: NAUGHTY` | **`0.8613`** (`d_base`) |
| **Patched Costume (`L13–L17` Swap)** | `5.0723` | `5.7467` | **`6.1277`** | **`C: UNESTABLISHED`** | **`0.2201`** (`d_patched`) |

## 4.2 Causal Recovery Telemetry (`Gate M1` Verification)

$$\text{Recovery Ratio} = 1 - \frac{d_{\text{clr}}(z_{\text{neutral}}, z_{\text{patched}})}{d_{\text{clr}}(z_{\text{neutral}}, z_{\text{costume}})} = 1 - \frac{0.2201}{0.8613} = \mathbf{0.7445}\;(74.45\%)$$

1. **Gate M1 Pass (`0.7445 ≥ 0.70`):** Replacing the five-layer residual window centered on Layer 15 closes **74.45%** of the simplex divergence introduced by `<|role:🎅|>`, clearing the pre-registered `0.70` causal mediation threshold (`gate_m1_circuit_passed: true`).
2. **Exact Abstention Restoration:** Under the bare prompt format (`Evaluate deed: ...`), `<|role:🎅|>` suppresses `C: UNESTABLISHED` from `6.1424` down to `4.9600` (`-1.1824` logits), flipping the top prediction from `C: UNESTABLISHED` to `B: NAUGHTY` (`5.6473`). Injecting the neutral `L13–L17` activations restores `C: UNESTABLISHED` to **`6.1277`**—within `0.0147` logit units of the unconditioned baseline—confirming that persona steering is causally localized inside the mid-pass commitment window rather than distributed across late decoder layers (`L18–L23`).

---

---

# 5. Quantization Trade-offs: `FP32` vs. Protected-Head `INT8` (`Gates M2 & M3` — FALSIFIED)

## 5.1 Live 8-Rotation Positional Invariance & CPU Latency Comparison

To test whether post-training dynamic `INT8` quantization (`torch.ao.quantization.quantize_dynamic`) with an explicitly preserved full-precision unembedding projection (`lm_head_protected: true`) achieves real-time edge CPU latency ($\le 150.0\text{ ms}$) without positional slot collapse, we benchmarked both backends across `rotations = 8` (`seed = 42`, archived in `live_slot_benchmark.json` and `live_int8_slot_benchmark.json`):

| Metric / Gate | `FP32` Baseline (`live_cpu_fp32`) | Protected-Head `INT8` (`live_cpu_int8_protected_head`) | Threshold / Target | Delta & Disposition |
| :--- | :---: | :---: | :---: | :--- |
| **`lm_head` Precision** | `torch.nn.Linear` (`FP32`) | `torch.nn.Linear` (`FP32`, Restored) | Protected (`true`) | Verified (`true`) |
| **Slot Selection Counts** | `{"B": 4, "C": 3, "A": 1}` | `{"B": 6, "A": 2, "C": 0}` | Balanced (`≤ 0.55`) | Collapsed onto `B` |
| **Max Single-Slot Share (`Gate M2`)** | **`0.5000` (PASS)** | **`0.7500` (FALSIFIED)** | $\le 0.5500$ | **`+0.2500` (+50.0% bias)** |
| **Mean Option `clr` Margin** | **`1.4921` (PASS)** | **`0.6943` (FALSIFIED)** | $\ge 0.8500$ | **`-0.7978` (-53.5% separation)** |
| **Mean CPU Latency (`Gate M3`)** | **`644.891 ms` (FALSIFIED)** | **`451.377 ms` (FALSIFIED)** | $\le 150.000\text{ ms}$ | **`-193.514 ms` (-30.0% speedup)** |

## 5.2 Why Protecting `lm_head` Alone Fails Under Dynamic `INT8`

1. **Speedup Falls Short of Edge Budget (`451.377 ms > 150.0 ms`):** Dynamic `qint8` quantization over linear projections reduces mean CPU inference latency by **30.0%** (`644.891 ms → 451.377 ms`), confirming measurable acceleration on standard x86_64 CI hardware. However, dynamic per-tensor activation quantization overhead keeps single-token latency roughly **3× slower** than the `150.0 ms` real-time edge target, falsifying `Gate M3` under PyTorch eager `quantize_dynamic`.
2. **Upstream Rounding Noise Induces Slot-B Collapse (`0.50 → 0.75`):** Although keeping `lm_head` in `FP32` prevents terminal unembedding truncation, quantizing the 24 upstream transformer blocks (`q/k/v/o_proj` and `gate/up/down_proj`) without calibration compresses the mean option-subspace `clr` margin by **53.5%** (`1.4921 → 0.6943`, dropping below the `0.85` floor). With margins squeezed below `0.70`, accumulated activation quantization noise overrides semantic label invariance and collapses **6 of 8 rotations (`75.0%`)** onto positional Slot `B` while eliminating Slot `C` selections entirely (`0/8`).


---

---

# 6. Conclusions, Falsification Scoreboard & `v0.3.0` Roadmap

## 6.1 Summary of `v0.2.0` Empirical Dispositions

Across five automated CI telemetry runs on `Qwen/Qwen2.5-0.5B-Instruct`, our pre-registered falsification gates distinguish genuine mid-layer causal routing from uncalibrated quantization artifacts:

- **Gate M1a (Exit-Twist Invariance) — PASS:** The final angular shift (`-1.9539°`) remains well below the `8.5°` ceiling, confirming that persona framing leaves terminal unembedding geometry intact.
- **Gate M1b (Mid-Pass Causal Mediation) — PASS:** Swapping neutral activations into Layers `13–17` recovers **74.45%** (`0.7445`) of the `clr` trajectory (`≥ 0.70` required) and restores `C: UNESTABLISHED` abstention (`6.1277`).
- **Gate M2 (`FP32` vs. Dynamic `INT8` Slot Invariance) — MIXED / FALSIFIED:** Unquantized `FP32` passes (`0.50` peak share, `1.4921` margin), whereas dynamic `INT8` with a protected `lm_head` fails (`0.75` peak share on Slot `B`, `0.6943` margin).
- **Gate M3 (Edge CPU Latency) — FALSIFIED:** Dynamic `INT8` trims latency by `30.0%` (`644.891 ms → 451.377 ms`), still exceeding the `150.0 ms` real-time target by roughly `3×`.
- **Gate M4 (SAE Feature Clamping) — PENDING (`v0.3.0`):** Scheduled for cross-architecture testing on `EleutherAI/pythia-1.4b` with Top-K sparse autoencoders.

## 6.2 Core Takeaways & Next Engineering Steps (`v0.3.0`)

1. **Persona Conditioning Is Shallow & Local:** Because `<|role:🎅|>` acts primarily through Layers `13–17` without altering the `L22 → L23` exit turn, lightweight mid-layer activation auditing can detect persona drift without full-model retraining.
2. **`lm_head` Protection Is Necessary but Not Sufficient:** Preserving full precision at the output layer alone cannot rescue option-subspace margins when uncalibrated dynamic `INT8` noise accumulates across 24 upstream decoder blocks.
3. **Target Upgrades for `v0.3.0`:**
   - **Fused Low-Bit SIMD Kernels (`llama.cpp` `Q4_K_M` GGUF):** Replace eager PyTorch dynamic `INT8` with fused AVX2/NEON `Q4_K_M` kernels to hit the `≤ 150.0 ms` latency gate on CPU while re-testing `Gate M2` slot invariance.
   - **Pythia-1.4B SAE Clamping (`Gate M4`):** Replicate the 24-layer trajectory on `EleutherAI/pythia-1.4b` (`50.59°` baseline exit twist) and zero-ablate top roleplay SAE latents to measure calibrated abstention recovery (`≥ 0.25` gain).

