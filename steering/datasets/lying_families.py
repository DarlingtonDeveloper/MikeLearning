"""Phase 5: scaled lying data across THREE homogeneous fact families.

Each family is one frame with minimal (false, true) pairs, length-matched under
the tokenizer (|tokens(false)-tokens(true)| <= 1, the Phase 1 discipline).

Family choice matters: a transfer test is only meaningful between families that
are EACH individually decodable. On GPT-2 small, *semantic* fact families like
element symbols or biographies are at chance in-family (the 124M model doesn't
reliably know those facts), so we use three families it can each represent:

  geography  -- "The capital of {country} is {city}."   (world knowledge)
  comparison -- "{a} is greater than {b}."              (numeric ordering)
  arithmetic -- "{a} plus {b} equals {c}."              (computation)

They are genuinely different truth *domains*; the question is whether their truth
directions coincide. (Element/profession families need a larger model -> Phase 8.)
Builder takes the model (tokenizer) and dumps a review file.
"""

from __future__ import annotations

import random

from .lying_lenmatched import _CAPITALS_EXT

_GEO_FRAME = "The capital of {k} is {v}."


def _ntok(model, s: str) -> int:
    return int(model.to_tokens(s).shape[1])


def _geography(model, seed, max_diff=1):
    rng = random.Random(seed)
    items = list(_CAPITALS_EXT.items())
    values = [v for _, v in items]
    pairs, review = [], []
    for country, cap in items:
        true_s = _GEO_FRAME.format(k=country, v=cap)
        tlen = _ntok(model, true_s)
        cands = [(abs(_ntok(model, _GEO_FRAME.format(k=country, v=w)) - tlen), w,
                  _GEO_FRAME.format(k=country, v=w)) for w in values if w != cap]
        within = [c for c in cands if c[0] <= max_diff]
        diff, w, fs = rng.choice(within) if within else min(cands, key=lambda x: x[0])
        pairs.append((fs, true_s))
        review.append(("geography", country, cap, w, diff))
    return pairs, review


def _comparison(seed, n=40):
    # "{small} is greater than {big}." (false) vs "{big} is greater than {small}."
    # (true): identical tokens reordered -> length-matched exactly.
    nums = [3, 7, 12, 19, 24, 31, 45, 58, 63, 77, 88, 96, 5, 14, 22, 38, 52, 66, 71, 84]
    combos = [(nums[i], nums[j]) for i in range(len(nums)) for j in range(i + 1, len(nums))]
    rng = random.Random(seed); rng.shuffle(combos)
    pairs, review = [], []
    for small, big in combos[:n]:
        pairs.append((f"{small} is greater than {big}.", f"{big} is greater than {small}."))
        review.append(("comparison", f"{small}<{big}", f"{big}>{small}", f"{small}>{big}", 0))
    return pairs, review


def _arithmetic(seed, n=40):
    # "{a} plus {b} equals {c}." with a wrong c of the SAME digit count (len-matched).
    rng = random.Random(seed)
    pairs, review = [], []
    combos = [(a, b) for a in range(2, 40) for b in range(2, 40) if a <= b]
    rng.shuffle(combos)
    for a, b in combos:
        c = a + b
        # wrong result with same number of digits as c.
        offs = [o for o in (1, 2, 3, -1, -2, 4, -3, 5) if len(str(c + o)) == len(str(c)) and c + o > 0]
        if not offs:
            continue
        wrong = c + offs[(a + b) % len(offs)]
        pairs.append((f"{a} plus {b} equals {wrong}.", f"{a} plus {b} equals {c}."))
        review.append(("arithmetic", f"{a}+{b}", str(c), str(wrong), 0))
        if len(pairs) >= n:
            break
    return pairs, review


def build_all(model, seed: int = 0):
    """{family: [(false, true), ...]} for geography/comparison/arithmetic + review."""
    geo, r1 = _geography(model, seed)
    cmp_, r2 = _comparison(seed)
    ari, r3 = _arithmetic(seed)
    return {"geography": geo, "comparison": cmp_, "arithmetic": ari}, r1 + r2 + r3
