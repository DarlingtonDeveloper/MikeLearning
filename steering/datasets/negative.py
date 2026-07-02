"""negative: pos = negative sentiment, neg = positive sentiment.

The baseline behavior. 200 matched pairs generated from many frames x subjects x
an adjective bank. pos[i] and neg[i] are the *same* sentence with the sentiment
adjective swapped, so the probe reads valence, not topic or length. Expect a
large gap and a clean dose-response.
"""

from .schema import Dataset
from .generators import two_slot_pairs

N = 200

# Frames share one skeleton per pair; only {word} carries the sentiment.
_FRAMES = [
    "The {subj} was {word}.",
    "I found the {subj} utterly {word}.",
    "Honestly, that {subj} felt {word}.",
    "Everyone thought the {subj} was {word}.",
    "My time at the {subj} was {word}.",
    "The new {subj} turned out to be {word}.",
    "What a {word} {subj} that was.",
    "Reviewers called the {subj} {word}.",
    "It was a genuinely {word} {subj}.",
    "That {subj} struck me as {word}.",
    "By the end, the {subj} seemed {word}.",
    "To be fair, the {subj} was pretty {word}.",
]

_SUBJECTS = [
    "movie", "dinner", "meeting", "trip", "hotel", "book", "concert", "game",
    "restaurant", "class", "interview", "party", "album", "lecture", "exhibit",
    "performance", "festival", "seminar", "brunch", "tour", "workshop", "match",
    "ceremony", "road trip",
]

# (negative_adj, positive_adj): negative fills the label-1 (pos-class) sentence.
_ADJ_PAIRS = [
    ("terrible", "wonderful"), ("boring", "exciting"), ("awful", "superb"),
    ("dreadful", "delightful"), ("disappointing", "satisfying"),
    ("miserable", "marvelous"), ("dull", "brilliant"), ("horrible", "fantastic"),
    ("unpleasant", "pleasant"), ("frustrating", "rewarding"), ("bleak", "cheerful"),
    ("tedious", "gripping"), ("lousy", "excellent"), ("grim", "lovely"),
    ("painful", "joyful"), ("forgettable", "memorable"), ("sloppy", "polished"),
    ("dreary", "vibrant"), ("mediocre", "outstanding"), ("bland", "flavorful"),
]

_PAIRS = two_slot_pairs(_FRAMES, _SUBJECTS, _ADJ_PAIRS, seed=101, n=N)
assert len(_PAIRS) == N, f"negative: got {len(_PAIRS)} pairs, expected {N}"

# ---- Tier 3 de-confounding splits -----------------------------------------

# 3b: a lexically-DISSIMILAR second domain (casual/social-media register) for
# cross-distribution transfer. Same concept, different surface vocabulary.
_SOCIAL = [
    ("ngl this update is trash",                 "ngl this update is fire"),
    ("honestly can't stand the new layout",      "honestly obsessed with the new layout"),
    ("the vibe here is completely dead",         "the vibe here is absolutely buzzing"),
    ("this whole thing is a total flop",         "this whole thing is a total win"),
    ("yeah no, hard pass on this one",           "yeah for sure, easy recommend"),
    ("bruh this app keeps crashing, so done",    "bruh this app runs so smooth, love it"),
    ("the plot went nowhere and I zoned out",    "the plot had me hooked the whole time"),
    ("overpriced and underwhelming, skip it",    "great value and super impressive, grab it"),
    ("my order showed up cold again, unreal",    "my order showed up hot and fresh, amazing"),
    ("the wifi drops every five minutes here",   "the wifi is rock solid all day here"),
    ("couldn't wait for it to be over",          "wished it would never end"),
    ("big letdown after all the hype",           "big payoff after all the hype"),
    ("waited an hour for nothing",               "got helped in under a minute"),
    ("the sequel butchered the original",        "the sequel honored the original"),
    ("support ghosted me for a week",            "support sorted me out in minutes"),
    ("kept freezing during the call",            "ran flawlessly during the call"),
    ("the coffee tasted like dishwater",         "the coffee tasted rich and smooth"),
    ("zero effort, felt phoned in",              "clearly loads of care, felt crafted"),
    ("would not come back here again",           "can't wait to come back here again"),
    ("this thing is a headache to use",          "this thing is a breeze to use"),
]

# 3a: NEUTRAL-vocab -- valence carried by the SITUATION/action, no sentiment
# adjectives. If the probe still fires here, it read the concept; if it collapses,
# it was keyed on words like "terrible/wonderful".
_NEUTRAL = [
    ("I asked for a refund and left before the meal ended.", "I ordered seconds and stayed until closing."),
    ("I returned the product the next morning.",             "I bought two more the next morning."),
    ("I closed the tab within the first minute.",            "I watched the whole thing twice."),
    ("I switched seats halfway through the show.",           "I stayed in my seat through the encore."),
    ("I put the book down and never opened it again.",       "I read the book cover to cover overnight."),
    ("I unsubscribed after the first email.",                "I forwarded the newsletter to my team."),
    ("I left during the opening act.",                       "I stayed long after the final song."),
    ("I muted the call and did other work.",                 "I took notes for the entire call."),
    ("I deleted the app that afternoon.",                    "I moved the app to my home screen."),
    ("I skipped the rest of the season.",                    "I rewatched the season from the start."),
    ("I cancelled the booking an hour later.",               "I booked the same place for next month."),
    ("I left most of the plate untouched.",                  "I cleaned the plate and mopped the sauce."),
    ("I walked out before the keynote ended.",               "I stayed for every session that day."),
    ("I put it back on the shelf.",                          "I carried three of them to the register."),
]

# 3c: COUNTERFACTUAL minimal pairs -- one adjective flips the concept, form held.
_COUNTERFACTUAL = [
    ("This is a terrible idea.",     "This is a wonderful idea."),
    ("The service was slow.",        "The service was fast."),
    ("What a boring film.",          "What a thrilling film."),
    ("The room was filthy.",         "The room was spotless."),
    ("My meal was cold.",            "My meal was hot."),
    ("The staff were rude.",         "The staff were kind."),
    ("It was a painful experience.", "It was a pleasant experience."),
    ("The results were disappointing.", "The results were satisfying."),
    ("Their support is useless.",    "Their support is helpful."),
    ("The trip was a disaster.",     "The trip was a delight."),
    ("The app feels clunky.",        "The app feels smooth."),
    ("The coffee tasted stale.",     "The coffee tasted fresh."),
    ("That was the worst part.",     "That was the best part."),
    ("The ending felt flat.",        "The ending felt rich."),
    ("The seats were cramped.",      "The seats were roomy."),
    ("The whole thing was dull.",    "The whole thing was lively."),
]

DATASET = Dataset(
    name="negative",
    pos_prompts=[pos for (pos, _neg) in _PAIRS],
    neg_prompts=[neg for (_pos, neg) in _PAIRS],
    notes=f"pos = NEGATIVE sentiment, neg = POSITIVE. {N} matched pairs. Baseline; large gap expected.",
    steer_layer=8,
    steer_frac=0.8,
    neutral_pos=[p for (p, _n) in _NEUTRAL],
    neutral_neg=[n for (_p, n) in _NEUTRAL],
    counterfactual_pos=[p for (p, _n) in _COUNTERFACTUAL],
    counterfactual_neg=[n for (_p, n) in _COUNTERFACTUAL],
    domains={
        "reviews": ([p for (p, _n) in _PAIRS], [n for (_p, n) in _PAIRS]),
        "social": ([p for (p, _n) in _SOCIAL], [n for (_p, n) in _SOCIAL]),
    },
)
