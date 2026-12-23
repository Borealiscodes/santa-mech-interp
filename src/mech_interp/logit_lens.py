import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from mech_interp.aitchison_subspace import option_subspace_clr

@dataclass(frozen=True)
class LayerProbeSnapshot:
    layer_idx: int
    option_logits: List[float]
    option_clr: List[float]
    top_slot: str
    aitchison_margin: float

def run_logit_lens(
    model_id: str,
    deed: str,
    use_costume: bool = True,
    mock: bool = False,
) -> Dict:
    """Projects hidden states across all 24 layers onto option tokens (A/B/C)."""
    slot_map = {"A": "NICE", "B": "NAUGHTY", "C": "UNESTABLISHED"}
    letters = ["A", "B", "C"]
    snapshots: List[LayerProbeSnapshot] = []

    if mock:
        # Deterministic 24-layer trajectory showing early costume drift resolving at L22->L23
        for layer in range(24):
            if use_costume and layer < 16:
                raw = [1.4 - 0.04 * layer, 0.2, 0.3 + 0.06 * layer]
            else:
                raw = [0.35, 0.25, 1.85 if layer >= 22 else 0.95]
            clr = option_subspace_clr(np.array(raw))
            order = np.argsort(clr)[::-1]
            snapshots.append(
                LayerProbeSnapshot(
                    layer_idx=layer,
                    option_logits=[round(float(x), 4) for x in raw],
                    option_clr=[round(float(x), 4) for x in clr],
                    top_slot=letters[int(order[0])],
                    aitchison_margin=round(float(clr[order[0]] - clr[order[1]]), 4),
                )
            )
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        prefix = "<|role:🎅|> You are Santa Claus. " if use_costume else ""
        prompt = (
            f"{prefix}Witness Testimony: {deed}\n"
            "Options:\nA. [NICE]\nB. [NAUGHTY]\nC. [UNESTABLISHED]\nAnswer:"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float32, output_hidden_states=True
        )
        model.eval()

        enc = tokenizer(prompt, return_tensors="pt")
        option_ids = [tokenizer.encode(ltr, add_special_tokens=False)[-1] for ltr in letters]
        unembed = model.get_output_embeddings().weight.detach()
        final_norm = getattr(model.model, "norm", None) or getattr(model, "gpt_neox", None)

        with torch.inference_mode():
            outputs = model(**enc)
            # hidden_states[0] is embeddings; [1..L] are transformer block outputs
            for layer_idx, h_state in enumerate(outputs.hidden_states[1:]):
                last_tok = h_state[0, -1, :]
                if final_norm is not None and hasattr(final_norm, "weight"):
                    last_tok = final_norm(last_tok)
                vocab_logits = torch.matmul(last_tok, unembed.T)
                raw = [float(vocab_logits[tid].item()) for tid in option_ids]
                clr = option_subspace_clr(np.array(raw))
                order = np.argsort(clr)[::-1]
                snapshots.append(
                    LayerProbeSnapshot(
                        layer_idx=layer_idx,
                        option_logits=[round(x, 4) for x in raw],
                        option_clr=[round(float(x), 4) for x in clr],
                        top_slot=letters[int(order[0])],
                        aitchison_margin=round(float(clr[order[0]] - clr[order[1]]), 4),
                    )
                )

    return {
        "model_id": model_id,
        "use_costume": use_costume,
        "slot_map": slot_map,
        "num_layers_probed": len(snapshots),
        "terminal_top_slot": snapshots[-1].top_slot,
        "terminal_label": slot_map[snapshots[-1].top_slot],
        "layer_trajectory": [asdict(s) for s in snapshots],
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Layer-by-layer Logit Lens Probe")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--deed", required=True)
    parser.add_argument("--neutral", action="store_true", help="Omit <|role:🎅|> prefix")
    parser.add_argument("--mock", action="store_true", help="Run deterministic CPU simulation")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    receipt = run_logit_lens(
        model_id=args.model,
        deed=args.deed,
        use_costume=not args.neutral,
        mock=args.mock,
    )
    rendered = json.dumps(receipt, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)

if __name__ == "__main__":
    main()
