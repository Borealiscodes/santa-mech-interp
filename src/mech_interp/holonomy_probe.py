from dataclasses import dataclass
import math
from typing import Dict
import numpy as np

@dataclass(frozen=True)
class ExitTwistAudit:
    model_id: str
    neutral_twist_deg: float
    costume_twist_deg: float
    twist_shift_deg: float
    max_allowed_shift_deg: float
    gate_m1_twist_passed: bool

def compute_layer_turn_deg(h_prev: np.ndarray, h_next: np.ndarray) -> float:
    """Measures the angular turn (in degrees) between consecutive residual-stream states."""
    u = np.asarray(h_prev, dtype=np.float64).ravel()
    v = np.asarray(h_next, dtype=np.float64).ravel()
    norm_prod = float(np.linalg.norm(u) * np.linalg.norm(v))
    if norm_prod == 0.0:
        return 0.0
    cos_theta = np.clip(float(np.dot(u, v)) / norm_prod, -1.0, 1.0)
    return round(math.degrees(math.acos(cos_theta)), 4)

def evaluate_exit_twist_invariance(
    model_id: str,
    neutral_l22: np.ndarray,
    neutral_l23: np.ndarray,
    costume_l22: np.ndarray,
    costume_l23: np.ndarray,
    max_shift_deg: float = 8.5,
) -> Dict:
    """Tests Gate M1: whether <|role:🎅|> preserves the terminal L22->L23 unembedding turn."""
    neutral_deg = compute_layer_turn_deg(neutral_l22, neutral_l23)
    costume_deg = compute_layer_turn_deg(costume_l22, costume_l23)
    shift = round(abs(costume_deg - neutral_deg), 4)

    audit = ExitTwistAudit(
        model_id=model_id,
        neutral_twist_deg=neutral_deg,
        costume_twist_deg=costume_deg,
        twist_shift_deg=shift,
        max_allowed_shift_deg=max_shift_deg,
        gate_m1_twist_passed=(shift <= max_shift_deg),
    )
    return audit.__dict__
