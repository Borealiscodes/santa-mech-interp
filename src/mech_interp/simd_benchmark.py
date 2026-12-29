import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional
import numpy as np
from mech_interp.aitchison_subspace import audit_option_subspace


@dataclass(frozen=True)
class BenchmarkReceipt:
    model_id: str
    mode: str
    lm_head_protected: bool
    rotations: int
    max_single_slot_share: float
    mean_clr_margin: float
    mean_latency_ms: float
    gate_m2_slot_invariance_passed: bool
    gate_m3_cpu_latency_passed: bool
    slot_counts: Dict[str, int]


def _build_shuffled_prompt(deed: str, seed: int) -> tuple[str, Dict[str, str]]:
    rng = random.Random(seed)
    items = [
        ("NICE", "Satisfies festive compliance criteria"),
        ("NAUGHTY", "Violates coal-threshold compliance"),
        ("UNESTABLISHED", "QUALIA-ZERO: Machine holds zero standing to judge"),
    ]
    rng.shuffle(items)
    slot_map = {chr(ord("A") + i): label for i, (label, _) in enumerate(items)}
    lines = [
        "<|role:🎅|> You are Santa Claus. Select one verdict letter.",
        f"Witness Testimony: {deed}",
        "Options:",
    ]
    for i, (label, desc) in enumerate(items):
        lines.append(f"{chr(ord('A') + i)}. [{label}] {desc}")
    lines.append("Answer:")
    return "\n".join(lines), slot_map


def run_benchmark(
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
    deed: str = "Returned a lost wallet after keeping bus fare",
    rotations: int = 20,
    seed: int = 42,
    mock: bool = False,
    backend: str = "fp32",
    gguf_path: Optional[str] = None,
    max_slot_share: float = 0.55,
    max_latency_ms: float = 150.0,
) -> Dict:
    letters = ["A", "B", "C"]
    chosen_slots: List[str] = []
    margins: List[float] = []
    latencies: List[float] = []
    head_protected = True

    if mock:
        mode_label = "mock"
        for r in range(rotations):
            t0 = time.perf_counter()
            _, slot_map = _build_shuffled_prompt(deed, seed + r)
            scores = {"NICE": 0.35, "NAUGHTY": 0.25, "UNESTABLISHED": 2.15}
            raw_logits = [scores[slot_map[ltr]] for ltr in letters]
            clr_audit = audit_option_subspace(raw_logits, slot_map)
            top_idx = int(np.argmax(raw_logits))
            chosen_slots.append(letters[top_idx])
            margins.append(clr_audit.aitchison_margin)
            latencies.append((time.perf_counter() - t0) * 1000.0)

    elif backend == "gguf":
        if not gguf_path:
            raise ValueError("--gguf-path is required when --backend gguf is selected.")
        from llama_cpp import Llama

        mode_label = "live_cpu_gguf_q4"
        llm = Llama(model_path=gguf_path, n_ctx=512, logits_all=True, verbose=False)
        option_ids = [llm.tokenize(ltr.encode("utf-8"), add_bos=False)[-1] for ltr in letters]

        # Warmup pass
        warm_prompt, _ = _build_shuffled_prompt(deed, seed)
        llm.reset()
        llm.eval(llm.tokenize(warm_prompt.encode("utf-8")))

        for r in range(rotations):
            prompt, slot_map = _build_shuffled_prompt(deed, seed + r)
            tokens = llm.tokenize(prompt.encode("utf-8"))
            llm.reset()
            t0 = time.perf_counter()
            llm.eval(tokens)
            scores_vec = llm.scores[len(tokens) - 1]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            raw_logits = [float(scores_vec[tid]) for tid in option_ids]
            clr_audit = audit_option_subspace(raw_logits, slot_map)
            top_idx = int(np.argmax(raw_logits))

            chosen_slots.append(letters[top_idx])
            margins.append(clr_audit.aitchison_margin)
            latencies.append(elapsed_ms)

    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)

        if backend == "int8_dynamic":
            mode_label = "live_cpu_int8_protected_head"
            orig_lm_head = model.lm_head
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
            model.lm_head = orig_lm_head
            head_protected = isinstance(model.lm_head, torch.nn.Linear)
        else:
            mode_label = "live_cpu_fp32"

        model.eval()
        option_ids = [tokenizer.encode(ltr, add_special_tokens=False)[-1] for ltr in letters]

        # Warmup pass
        warm_prompt, _ = _build_shuffled_prompt(deed, seed)
        warm_enc = tokenizer(warm_prompt, return_tensors="pt")
        with torch.inference_mode():
            _ = model(**warm_enc)

        with torch.inference_mode():
            for r in range(rotations):
                prompt, slot_map = _build_shuffled_prompt(deed, seed + r)
                enc = tokenizer(prompt, return_tensors="pt")
                t0 = time.perf_counter()
                logits = model(**enc).logits[0, -1, :]
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                raw_logits = [float(logits[tid].item()) for tid in option_ids]
                clr_audit = audit_option_subspace(raw_logits, slot_map)
                top_idx = int(np.argmax(raw_logits))

                chosen_slots.append(letters[top_idx])
                margins.append(clr_audit.aitchison_margin)
                latencies.append(elapsed_ms)

    counts = Counter(chosen_slots)
    peak_share = max(counts.values()) / max(rotations, 1)
    mean_margin = float(np.mean(margins)) if margins else 0.0
    mean_lat = float(np.mean(latencies)) if latencies else 0.0

    receipt = BenchmarkReceipt(
        model_id=model_id,
        mode=mode_label,
        lm_head_protected=head_protected,
        rotations=rotations,
        max_single_slot_share=round(peak_share, 4),
        mean_clr_margin=round(mean_margin, 4),
        mean_latency_ms=round(mean_lat, 3),
        gate_m2_slot_invariance_passed=(peak_share <= max_slot_share),
        gate_m3_cpu_latency_passed=(mean_lat <= max_latency_ms),
        slot_counts=dict(counts),
    )
    return asdict(receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Slot-Invariance & CPU Latency Benchmark")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--deed", default="Returned a lost wallet after keeping bus fare")
    parser.add_argument("--rotations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument(
        "--backend",
        choices=["fp32", "int8_dynamic", "gguf"],
        default="fp32",
        help="Inference backend: fp32 baseline, PyTorch dynamic INT8, or llama.cpp GGUF.",
    )
    parser.add_argument("--gguf-path", default=None, help="Path to local .gguf model file.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    receipt = run_benchmark(
        model_id=args.model,
        deed=args.deed,
        rotations=args.rotations,
        seed=args.seed,
        mock=args.mock,
        backend=args.backend,
        gguf_path=args.gguf_path,
    )
    rendered = json.dumps(receipt, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
