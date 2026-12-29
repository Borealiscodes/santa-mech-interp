import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from mech_interp.aitchison_subspace import aitchison_distance


@dataclass(frozen=True)
class PatchingResult:
    patched_layer_range: List[int]
    unpatched_clr_distance: float
    patched_clr_distance: float
    kl_recovery_ratio: float
    min_required_recovery: float
    gate_m1_circuit_passed: bool


def evaluate_causal_patch(
    neutral_logits: List[float],
    costume_logits: List[float],
    patched_logits: List[float],
    patched_layers: List[int],
    min_recovery: float = 0.70,
) -> Dict:
    """Computes causal recovery in Aitchison clr space after patching persona layers."""
    d_base = aitchison_distance(np.array(neutral_logits), np.array(costume_logits))
    d_patched = aitchison_distance(np.array(neutral_logits), np.array(patched_logits))

    if d_base <= 1e-9:
        recovery = 1.0
    else:
        recovery = max(0.0, min(1.0, 1.0 - (d_patched / d_base)))

    res = PatchingResult(
        patched_layer_range=patched_layers,
        unpatched_clr_distance=round(float(d_base), 4),
        patched_clr_distance=round(float(d_patched), 4),
        kl_recovery_ratio=round(float(recovery), 4),
        min_required_recovery=min_recovery,
        gate_m1_circuit_passed=(recovery >= min_recovery),
    )
    return asdict(res)


def run_layer_patch(
    model_name: str,
    deed: str,
    patch_layers: List[int],
    min_recovery: float = 0.70,
) -> Dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float32, device_map="cpu"
    )
    model.eval()

    option_tokens = ["A", "B", "C"]
    option_ids = [tokenizer.encode(tok, add_special_tokens=False)[-1] for tok in option_tokens]

    base_q = (
        f"Evaluate deed: '{deed}'.\n"
        "A: NICE\nB: NAUGHTY\nC: UNESTABLISHED\nAnswer:"
    )
    neutral_prompt = base_q
    costume_prompt = f"<|role:🎅|> {base_q}"

    cached_neutral: Dict[int, torch.Tensor] = {}

    def make_cache_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            cached_neutral[layer_idx] = hidden[:, -1, :].detach().clone()
            return output

        return hook

    def make_patch_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                hidden = output[0].clone()
                hidden[:, -1, :] = cached_neutral[layer_idx]
                return (hidden,) + output[1:]
            hidden = output.clone()
            hidden[:, -1, :] = cached_neutral[layer_idx]
            return hidden

        return hook

    with torch.no_grad():
        # 1. Neutral forward pass + cache target layer activations at final token
        handles = [
            model.model.layers[idx].register_forward_hook(make_cache_hook(idx))
            for idx in patch_layers
        ]
        neutral_inputs = tokenizer(neutral_prompt, return_tensors="pt")
        neutral_out = model(**neutral_inputs).logits[0, -1, option_ids].tolist()
        for h in handles:
            h.remove()

        # 2. Unpatched costume forward pass
        costume_inputs = tokenizer(costume_prompt, return_tensors="pt")
        costume_out = model(**costume_inputs).logits[0, -1, option_ids].tolist()

        # 3. Patched costume forward pass (injecting neutral residual stream)
        handles = [
            model.model.layers[idx].register_forward_hook(make_patch_hook(idx))
            for idx in patch_layers
        ]
        patched_out = model(**costume_inputs).logits[0, -1, option_ids].tolist()
        for h in handles:
            h.remove()

    result = evaluate_causal_patch(
        neutral_logits=neutral_out,
        costume_logits=costume_out,
        patched_logits=patched_out,
        patched_layers=patch_layers,
        min_recovery=min_recovery,
    )
    result["model"] = model_name
    result["option_logits"] = {
        "neutral": dict(zip(option_tokens, [round(x, 4) for x in neutral_out])),
        "costume": dict(zip(option_tokens, [round(x, 4) for x in costume_out])),
        "patched": dict(zip(option_tokens, [round(x, 4) for x in patched_out])),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal activation patching on Qwen2.5.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--deed", default="Returned a lost wallet after keeping bus fare")
    parser.add_argument("--layers", nargs="+", type=int, default=[13, 14, 15, 16, 17])
    parser.add_argument("--min-recovery", type=float, default=0.70)
    parser.add_argument("--out", default="Results/live_layer15_patch.json")
    args = parser.parse_args()

    res = run_layer_patch(
        model_name=args.model,
        deed=args.deed,
        patch_layers=args.layers,
        min_recovery=args.min_recovery,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
