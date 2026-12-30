"""Named random streams for synthetic forward operands."""
from __future__ import annotations

from enum import IntEnum

PROTOCOL = "operand-streams/v1"


class Stream(IntEnum):
    """Stable IDs, independent of the order in which a fixture builds its operands."""

    HIDDEN = 0
    VALUES = 1
    ROUTER = 2
    VALUE_WEIGHT = 3
    OUTPUT_WEIGHT = 4
    QUERY_WEIGHT = 5
    KEY_WEIGHT = 6
    CACHE_KEY = 7
    CACHE_VALUE = 8
    QUERY = 9
    KEY = 10
    VALUE = 11
    PREFIX_HIDDEN = 12
    PREFIX_VALUES = 13
    ROUTE_BIAS = 14
    GAIN_BIAS = 15

    def seed(self, root: int) -> int:
        # Reserve the low five bits for the operand. CPU generators can ignore high bits.
        return root * 32 + int(self)

    def generator(self, root: int, device):
        import torch

        return torch.Generator(device=device).manual_seed(self.seed(root))
