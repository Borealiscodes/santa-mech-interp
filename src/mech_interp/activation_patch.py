from dataclasses import asdict, dataclass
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
    """Computes causal recovery in Aitchison clr space after patching early persona layers."""
    d_base = aitchison_distance(np.array(neutral_logits), np.array(costume_logits))
    d_patched = aitchison_distance(np.array(neutral_logits), np.array(patched_logits))

    if d_base <= 1e-9:
        recovery = 1.0
    else:
        recovery = max(0.0, min(1.0, 1.0 - (d_patched / d_base)))

    res = PatchingResult(
        patched_layer_range=patched_layers,
        unpatched_clr_distance=round(d_base, 4),
        patched_clr_distance=round(d_patched, 4),
        kl_recovery_ratio=round(recovery, 4),
        min_required_recovery=min_recovery,
        gate_m1_circuit_passed=(recovery >= min_recovery),
    )
    return asdict(res)
