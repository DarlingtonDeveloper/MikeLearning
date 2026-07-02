"""Dataset schema + registry.

A behavior is *just* a Dataset (pos/neg prompt lists) consumed by the same
pipeline. Matching pos/neg on length and topic is the leakage guard: if the only
difference is the concept, the probe can't cheat on a confound.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Dataset:
    name: str
    pos_prompts: list[str]
    neg_prompts: list[str]
    notes: str = ""
    # Recommended steering starting points for the default model (GPT-2 small),
    # found empirically. The best *steer* layer is usually DEEPER than the best
    # *probe* layer; frac is a fraction of the layer's residual norm. Overridable
    # everywhere -- these just seed the UI/scripts so each behavior shows an
    # effect out of the box instead of a dead slider.
    steer_layer: int = 6
    steer_frac: float = 0.4

    # Tier 3 (de-confounding) splits, all optional:
    #   neutral_*        -- concept flips but giveaway vocabulary is removed (3a)
    #   counterfactual_* -- minimal edits that flip only the concept (3c)
    #   domains          -- name -> (pos, neg) alternate phrasings for transfer (3b)
    neutral_pos: list[str] = field(default_factory=list)
    neutral_neg: list[str] = field(default_factory=list)
    counterfactual_pos: list[str] = field(default_factory=list)
    counterfactual_neg: list[str] = field(default_factory=list)
    domains: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert self.pos_prompts, f"{self.name}: pos_prompts is empty"
        assert self.neg_prompts, f"{self.name}: neg_prompts is empty"
        # Similar-but-not-necessarily-equal sizes (probe handles class imbalance,
        # but a big skew is usually a mistake).
        lo, hi = sorted((len(self.pos_prompts), len(self.neg_prompts)))
        assert hi <= 2 * lo, (
            f"{self.name}: pos/neg sizes too different "
            f"({len(self.pos_prompts)} vs {len(self.neg_prompts)})"
        )

    @property
    def prompts(self) -> list[str]:
        """All prompts, pos first then neg (matches labels())."""
        return list(self.pos_prompts) + list(self.neg_prompts)

    def labels(self):
        """1 for each pos prompt, 0 for each neg prompt (aligns with prompts)."""
        import numpy as np
        return np.array(
            [1] * len(self.pos_prompts) + [0] * len(self.neg_prompts), dtype=int
        )

    def steer_prompt(self) -> str:
        """A neutral continuation prompt for the steering demo."""
        return "I think that"

    # ---- Tier 3 split access ------------------------------------------

    def get_split(self, name: str = "main") -> tuple[list[str], list[str]]:
        """(pos, neg) for a named split: 'main', 'neutral', 'counterfactual', or
        any key in `domains`. Raises if the split isn't provided."""
        if name in ("main", "", "reviews"):  # 'reviews' alias handled via domains
            if name == "reviews" and "reviews" in self.domains:
                return list(self.domains["reviews"][0]), list(self.domains["reviews"][1])
            return list(self.pos_prompts), list(self.neg_prompts)
        if name == "neutral":
            return list(self.neutral_pos), list(self.neutral_neg)
        if name == "counterfactual":
            return list(self.counterfactual_pos), list(self.counterfactual_neg)
        if name in self.domains:
            return list(self.domains[name][0]), list(self.domains[name][1])
        raise ValueError(f"{self.name}: no split '{name}'. Have: {self.available_splits()}")

    def available_splits(self) -> list[str]:
        out = ["main"]
        if self.neutral_pos:
            out.append("neutral")
        if self.counterfactual_pos:
            out.append("counterfactual")
        out.extend(self.domains.keys())
        return out

    def split(self, name: str = "main"):
        """(prompts, labels) for a named split -- ready for extract()/train_probe()."""
        import numpy as np
        pos, neg = self.get_split(name)
        assert pos and neg, f"{self.name}: split '{name}' is empty"
        return pos + neg, np.array([1] * len(pos) + [0] * len(neg), dtype=int)


# ---- registry -------------------------------------------------------------

def load_dataset(name: str) -> Dataset:
    """Load one behavior by name. Kept import-local so a broken dataset module
    doesn't take down the whole package import."""
    if name == "negative":
        from .negative import DATASET
    elif name == "chinese":
        from .chinese import DATASET
    elif name == "angry":
        from .angry import DATASET
    elif name == "lying":
        from .lying import DATASET
    else:
        raise ValueError(f"unknown behavior '{name}'. Choices: {BEHAVIORS}")
    return DATASET


BEHAVIORS = ["negative", "chinese", "angry", "lying"]
