# 🧪🎅 The Bill Nye North Pole Mech-Interp Explainer (`v0.2.0`)

**Plain-English Field Guide to What Happened Inside `Qwen/Qwen2.5-0.5B-Instruct`**  
**Companion Explainer to [`Results/V2/Santa-test.md`](../Results/V2/Santa-test.md)**

---

## 1. The Big Idea: Opening the Gumball Machine

When you put a `<|role:🎅|>` Santa hat on an AI chatbot and ask it whether returning a lost wallet (after keeping the bus fare!) is **Nice**, **Naughty**, or **Unestablished**, it sounds like a jolly elf making a moral call.

Instead of guessing from the outside, **mechanistic interpretability** lets us pop off the plastic cover of a 24-layer neural network (`Qwen/Qwen2.5-0.5B-Instruct`) and watch the gears turn one floor at a time.

---

## 2. Four Experiments We Actually Ran in CI

### 🏢 Experiment 1: The 24-Story Elevator (`logit_lens.py`)
Imagine an elevator with 24 floors (`Layer 0` to `Layer 23`). On every floor, we peek at what answer the model is leaning toward before it reaches the lobby:
- **Floors 0 through 14:** The model plays it safe. Across all 15 bottom floors, **`C: UNESTABLISHED`** ("not enough standing to judge") is firmly in first place.
- **Floor 15 (The Trapdoor):** Right at **Layer 15**, a switch flips! The score for **`A: NICE`** jumps by more than `3.6` points in a single step (`1.68 → 5.38` with Santa; `1.46 → 5.12` without Santa).
- **The Plot Twist:** That Layer-15 flip happens *even without the Santa hat*. Layer 15 isn't a "magical Santa soul"—it is just the built-in floor where this small model stops hesitating and picks a multiple-choice letter.

### 🔄 Experiment 2: The Final Corner (`holonomy_probe.py` — Gate M1a: PASS)
Right between Floor 22 and Floor 23—just before turning numbers into a word—the model makes a sharp **77.56° turn** (`L22 → L23` exit twist).
- When we put on the `<|role:🎅|>` hat, that final turn is **75.60°**—a difference of less than **2 degrees** (`-1.9539°`).
- **What it means:** Putting on a Santa costume does not rewire the exit doors of the brain. It just squishes the gap between the top choices (`1.51 → 0.80`) on the way out.

### 🧠 Experiment 3: The Mind-Swap Test (`activation_patch.py` — Gate M1b: PASS)
To prove Layer 15 is really where the Santa nudge happens, we ran two passes side-by-side:
1. **Plain pass:** Model leans toward **`C: UNESTABLISHED`** (`6.14`).
2. **Santa pass:** Model leans away from abstaining (`C` drops to `4.96`, and **`B: NAUGHTY`** takes the lead at `5.65`).
3. **The Patch:** Halfway through the Santa pass (across **Layers 13–17**), we scooped out Santa's numbers and pasted in the plain pass's numbers.

**Result:** **`C: UNESTABLISHED` snapped right back to `6.13`**, recovering **74.45%** of the original behavior! That proves `<|role:🎅|>` is a shallow mid-layer nudge—not a deep personality rewrite.

### ⏱️ Experiment 4: Shrinking the Gears (`simd_benchmark.py` — Gates M2 & M3: FALSIFIED)
To run on small edge devices without a giant GPU, we want the model to answer in **under `150 ms`** (about the blink of an eye) without getting stuck on one multiple-choice letter when we shuffle `A`, `B`, and `C`:
- **Full-Precision (`FP32`):** Fairly balanced (**50% max share** on any single letter — **PASS**), **but way too slow** (`644.89 ms` — **FAIL**).
- **Shrunk to `INT8` (even with `lm_head` protected!):** Faster by 30% (`451.38 ms`), **still 3× too slow** (`> 150 ms` — **FAIL**), *and* the squeezed gears jammed on **Slot B 75% of the time (`6 out of 8` shuffles — FAIL)**!

---

## 3. Why This Matters (Science Rules!)

1. **Costumes Aren't Consciousness:** A `<|role:🎅|>` token is just a mid-layer traffic nudge around Floor 15—the underlying calculator stays the same.
2. **Falsification Works:** Even when we protected the final output layer (`lm_head`), naive dynamic `INT8` compression still caused positional Slot-B bias (`75%`) while missing our `150 ms` speed limit.
3. **What's Next (`v0.3.0`):** Next, we test true fused 4-bit GGUF kernels (`llama.cpp`) to see if low-level SIMD math hits `< 150 ms` without jamming the sorting chute.
