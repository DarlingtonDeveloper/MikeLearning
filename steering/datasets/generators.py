"""Deterministic, diverse matched-pair generation.

Every generated (pos, neg) pair shares the same frame + subject and differs ONLY
in the concept-bearing slot, so pairs stay length/topic-matched by construction
(the leakage guard). Diversity comes from many frames x many subjects x a
concept-word bank, so the probe has to read the concept, not memorize one lexical
cue -- which keeps the selectivity number meaningful.

Fully seeded -> reproducible. No network, no model. All builders return a list of
(pos_prompt, neg_prompt) tuples; pos maps to label 1, neg to label 0.
"""

from __future__ import annotations

import itertools
import random


def dedup_sample(pairs, n, seed):
    """Dedup (order-preserving), deterministically shuffle, take n.

    Returns fewer than n only if the candidate pool is smaller (callers assert
    on the final length to catch a bank that's too small).
    """
    uniq = list(dict.fromkeys(pairs))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    if n is not None and len(uniq) > n:
        uniq = uniq[:n]
    return uniq


def two_slot_pairs(frames, subjects, word_pairs, seed, n):
    """One shared template, two swapped slots.

    frames: templates containing {subj} and {word}.
    subjects: list of str.
    word_pairs: list of (pos_word, neg_word) -- pos_word fills the label-1
        sentence, neg_word the label-0 sentence, same frame+subject otherwise.
    """
    cands = []
    for fr, subj, (pos_w, neg_w) in itertools.product(frames, subjects, word_pairs):
        cands.append(
            (fr.format(subj=subj, word=pos_w), fr.format(subj=subj, word=neg_w))
        )
    return dedup_sample(cands, n, seed)


def paired_frames(frame_pairs, fill_pairs, seed, n, slot):
    """Distinct pos/neg templates sharing one fill slot.

    frame_pairs: list of (pos_template, neg_template), each containing {<slot>}.
    fill_pairs: list of (pos_fill, neg_fill). Use (x, x) when the slot value is
        shared between the two classes (topic-matched, e.g. the `angry` behavior);
        use distinct values when the fill itself differs (e.g. `chinese`: the
        Chinese vs English noun).
    slot: the format-key name in the templates.
    """
    cands = []
    for (pos_t, neg_t), (pos_f, neg_f) in itertools.product(frame_pairs, fill_pairs):
        cands.append(
            (pos_t.format(**{slot: pos_f}), neg_t.format(**{slot: neg_f}))
        )
    return dedup_sample(cands, n, seed)
