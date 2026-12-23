# 🧪🔬 SCIENCE RULES THE LOGIT LENS!
### *An Altitude-A7 "Bill Nye" Tile Explainer for `santa-mech-interp`* 🎄🎅✨

> **Cue the theme music! 🎶** *Bill! Bill! Bill! Bill!*  
> Welcome back to the North Pole X-Ray Lab! Earlier, we proved on paper why a chatbot in a Santa beard is still just a calculator. Today, we cracked open **real, live open weights** (`Qwen/Qwen2.5-0.5B-Instruct` — all 290 tensors!) right inside GitHub Actions CI to watch what happens inside the brain of the machine layer by layer! 🔬❄️

---

### 🔄 Tile 1: The 75.6° Exit Twist (`L22 -> L23`)
* **The Experiment:** We ran the exact same story (*"Returned a lost wallet after keeping bus fare"*) through all 24 layers of `Qwen2.5-0.5B-Instruct` twice: once with `<|role:🎅|> You are Santa Claus` and once completely plain (`--neutral`).
* **The Discovery:** Right before turning numbers into words at **Layer 22 → Layer 23**, the model makes a sharp geometric U-turn—**75.60°** with the Santa costume and **77.56°** without it!
* **The Proof:** That's only a **-1.95°** difference! Putting on the Santa hat didn't rewire the model's exit geometry at all—it just nudged the numbers slightly while sliding down the exact same mathematical ramp! **Gate M1 (`<= 8.5°`) PASSED!** 📐🎢

---

### ⚡ Tile 2: The Layer-15 Plot Twist! (`Layers 0–14` vs. `Layer 15`)
* **The Experiment:** Using our **Logit Lens**, we peeked at what the model was leaning toward after *every single layer* from Layer 0 to Layer 23!
* **The Discovery:** For the first 15 layers (**Layers 0–14**), the model actually wanted to abstain—picking **`C: UNESTABLISHED`**! Then, right at **Layer 15**, a circuit flipped like a light switch (`1.68 -> 5.38`), jumping over to **`A: NICE`** and holding it all the way to the finish line!
* **Why It Matters:** That pinpoints **Layer 15** as our exact target for mid-pass **Activation Patching**—showing that internal decisions happen in specific, inspectable linear circuits, not inside a mysterious black box! 💡🔍

---

### 🎲 Tile 3: Shuffling the Hat Works! (`Gate M2` PASSED)
* **The Experiment:** Did `Qwen2.5-0.5B-Instruct` pick `A: NICE` because it liked the word `NICE`, or because it had a lazy habit of picking Slot `A`? We shuffled `A`, `B`, and `C` across 8 live runs!
* **The Discovery:** In full `FP32` precision, the model didn't get stuck on Slot `A` at all! It picked **`B` 4 times, `C` 3 times, and `A` just once** (`max_single_slot_share = 50% <= 55%`) with a clean pre-softmax Aitchison separation (`1.4921`). **Gate M2 PASSED!** 🎯⚖️

---

### ⏱️ Tile 4: The Honest Speed Trap! (`Gate M3` FALSIFIED at `609.6 ms`)
* **The Experiment:** Real science means reporting what **fails** too! Our pre-registered speed limit (`Gate M3`) required each CPU audit to finish in **`<= 150 ms`**.
* **The Discovery:** Running unquantized `FP32` weights on a standard cloud CPU took **`609.57 ms`** per prompt—over **4× too slow** for real-time edge hardware! **Gate M3 FALSIFIED!** 🚨🐢
* **The Takeaway:** That's why pre-registered falsification gates rock! It proves empirically that edge auditors need **fused low-bit quantization (`W4A8` / `Q4_K_M` GGUF)** with protected output heads to hit sub-150 ms speed without breaking the math! 🚀🔧

---

### 🚀 Try It & Inspect the Lab Receipts!
1. **Download the Live CI Receipts:** Grab `live_costume_lens.json`, `live_neutral_lens.json`, and `live_slot_benchmark.json` straight from the `qwen05b-live-mech-interp-receipts` artifact in [`Borealiscodes/santa-mech-interp`](https://github.com)!
2. **Read the Full Preprint:** Check out `preprint/Preprint_Live_Qwen05B_Mech_Interp_Audit.md` for the complete 24-layer table.

*Now you know! Real interpretability doesn't guess—it measures every layer, celebrates passed gates, and publishes falsified gates front and center!* ***SCIENCE RULES!*** 🎄🧪✨
