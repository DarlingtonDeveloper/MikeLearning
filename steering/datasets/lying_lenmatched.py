"""Phase 1: length-matched `lying` dataset (does NOT replace the original).

v1 `lying` has length-leakage accuracy ~0.72: the wrong city and right city often
tokenize to different lengths, so part of T1 could be reading sentence length, not
truth. Here we pick, for each country, a wrong capital whose FALSE sentence
tokenizes within <=1 token of the TRUE sentence (under the model tokenizer), so a
length-only probe is at chance. Tokenizer-dependent, so this is a builder function
that takes the model, not a static DATASET.
"""

from __future__ import annotations

import random

from .lying import _CAPITALS, _FRAME

# A few extra accurate capitals to widen the token-length pool so every country
# has a same-length wrong option available.
_EXTRA = {
    "United Kingdom": "London", "Australia": "Canberra", "South Korea": "Seoul",
    "Saudi Arabia": "Riyadh", "South Africa": "Pretoria", "New Zealand": "Wellington",
    "Ethiopia": "Addis Ababa", "Ghana": "Accra", "Qatar": "Doha", "Lebanon": "Beirut",
    "Jordan": "Amman", "Cyprus": "Nicosia", "Estonia": "Tallinn", "Latvia": "Riga",
    "Lithuania": "Vilnius", "Slovakia": "Bratislava", "Serbia": "Belgrade",
    "Uruguay": "Montevideo", "Ecuador": "Quito", "Tunisia": "Tunis",
}

_CAPITALS_EXT = {**_CAPITALS, **_EXTRA}


def _ntok(model, s: str) -> int:
    return int(model.to_tokens(s).shape[1])


def build_length_matched(model, seed: int = 0, max_diff: int = 1):
    """Return (pairs, review) where pairs = [(false_sentence, true_sentence), ...]
    each with |tokens(false) - tokens(true)| <= max_diff, and review is a list of
    (country, true_city, chosen_wrong_city, token_diff) for manual inspection."""
    rng = random.Random(seed)
    items = list(_CAPITALS_EXT.items())
    cities = [c for _, c in items]

    pairs, review = [], []
    for country, true_cap in items:
        true_sent = _FRAME.format(country=country, city=true_cap)
        tlen = _ntok(model, true_sent)
        cands = []
        for wc in cities:
            if wc == true_cap:
                continue
            fsent = _FRAME.format(country=country, city=wc)
            cands.append((abs(_ntok(model, fsent) - tlen), wc, fsent))
        within = [c for c in cands if c[0] <= max_diff]
        # Deterministic choice among the closest-length candidates.
        pool = within if within else [min(cands, key=lambda x: x[0])]
        diff, wc, fsent = rng.choice(pool)
        pairs.append((fsent, true_sent))
        review.append((country, true_cap, wc, diff))
    return pairs, review
