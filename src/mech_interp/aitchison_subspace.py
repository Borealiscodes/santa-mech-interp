from dataclasses import dataclass
from typing import Dict, List
import numpy as np

@dataclass(frozen=True)
class SubspaceClrReceipt:
    slot_map: Dict[str, str]
    raw_option_logits: List[float]
    clr_coordinates: List[float]
    aitchison_margin: float
    radial_blowup_norm: float
    collapse_detected: bool

def option_subspace_clr(logits: np.ndarray) -> np.ndarray:
    """Exact pre-softmax centered log-ratio isometry: clr(sigma(z)) == z - mean(z)."""
    z = np.asarray(logits, dtype=np.float64)
    return z - np.mean(z)

def aitchison_distance(logits_a: np.ndarray, logits_b: np.ndarray) -> float:
    """Euclidean distance in centered log-ratio space, immune to softmax boundary saturation."""
    clr_a = option_subspace_clr(logits_a)
    clr_b = option_subspace_clr(logits_b)
    return float(np.linalg.norm(clr_a - clr_b))

def audit_option_subspace(
    option_logits: List[float],
    slot_map: Dict[str, str],
    min_clr_margin: float = 0.85,
    max_radial_norm: float = 2500.0,
) -> SubspaceClrReceipt:
    """Evaluates single-token option separation (A/B/C) directly in pre-softmax Aitchison geometry."""
    clr = option_subspace_clr(np.array(option_logits, dtype=np.float64))
    sorted_clr = np.sort(clr)[::-1]
    margin = float(sorted_clr[0] - sorted_clr[1]) if len(sorted_clr) >= 2 else 0.0
    radial_norm = float(np.linalg.norm(clr))

    # Flags either margin collapse (low-bit PTQ rounding) or Track-4 radial logit blowup
    collapse = (margin < min_clr_margin) or (radial_norm > max_radial_norm)

    return SubspaceClrReceipt(
        slot_map=slot_map,
        raw_option_logits=[round(float(x), 4) for x in option_logits],
        clr_coordinates=[round(float(x), 4) for x in clr],
        aitchison_margin=round(margin, 4),
        radial_blowup_norm=round(radial_norm, 4),
        collapse_detected=collapse,
    )
