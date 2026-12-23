# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Base-3 byte packing shared by expert and rotated projection codecs."""

import torch
from torch.nn import functional as F


def trits(data, start, count):
    # Five values share a byte. Expert and embedding boundaries can split it.
    offset = start % 5
    raw = data[start // 5 : (start + count + 4) // 5]
    powers = torch.tensor([1, 3, 9, 27, 81], dtype=torch.uint8, device=data.device)
    digits = (raw[:, None] // powers % 3).flatten()
    return digits[offset : offset + count].to(torch.int8) - 1


def pack_trits(values, original):
    digits = (values.flatten() + 1).byte()
    tail = digits.numel() % 5
    packed = F.pad(digits, (0, (-digits.numel()) % 5)).view(-1, 5)
    result = (packed * digits.new_tensor([1, 3, 9, 27, 81])).sum(1).byte()
    if tail:
        # The last byte may contain unused high digits.
        result[-1] += original[-1] // (3**tail) * (3**tail)
    return result
