"""MER-R1 emotion-token micro reward."""

from .reward_computer import (
    LogitRewardComputer,
    LogitRewardConfig,
    create_logit_reward_computer,
)

__all__ = [
    "LogitRewardComputer",
    "LogitRewardConfig",
    "create_logit_reward_computer",
]
