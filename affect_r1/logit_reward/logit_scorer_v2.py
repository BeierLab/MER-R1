"""Category scoring required by MER-R1's micro confidence reward."""

import torch
import torch.nn.functional as F

try:
    from .emotion_token_map import EmotionTokenMap
except ImportError:
    from emotion_token_map import EmotionTokenMap


class LogitScorerV2:
    """Score one Level-1 emotion category at a single token position."""

    def __init__(self, token_map: EmotionTokenMap, epsilon: float = 1e-10):
        self.token_map = token_map
        self.epsilon = epsilon

    def compute_wheel_l1_score(
        self,
        logits: torch.Tensor,
        wheel_name: str,
        l1_category: str,
    ) -> torch.Tensor:
        is_1d = logits.dim() == 1
        if is_1d:
            logits = logits.unsqueeze(0)

        token_ids = self.token_map.get_wheel_l1_safe_tokens(wheel_name, l1_category)
        if not token_ids:
            result = torch.full((logits.size(0),), -100.0, device=logits.device)
            return result.squeeze(0) if is_1d else result

        token_tensor = torch.tensor(list(token_ids), dtype=torch.long, device=logits.device)
        probabilities = F.softmax(logits, dim=-1)[:, token_tensor].sum(dim=-1)
        score = torch.log(probabilities + self.epsilon)
        return score.squeeze(0) if is_1d else score


def create_logit_scorer(token_map: EmotionTokenMap) -> LogitScorerV2:
    return LogitScorerV2(token_map=token_map)
