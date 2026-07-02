"""angry: pos = angry text, neg = calm/neutral text, matched on topic.

200 matched pairs. Each pair shares a {topic} and contrasts a *lexically strong*
angry frame (furious, seething, rage, "punch a wall") against a genuinely calm
one (relaxed, at ease, "sipping tea"), so the difference-of-means captures the
emotional register rather than the shared subject. Diagnostics on GPT-2 small:
probe gap ~0.55 (clearly readable) and it steers toward aggression ("Stop!",
swearing) at deeper layers with a firm push -- hence the recommended
steer_layer/steer_frac below.
"""

from .schema import Dataset
from .generators import paired_frames

N = 200

# (angry_template, calm_template) -- anger carried by strong content words, not
# just punctuation; the calm counterpart is genuinely serene, same {topic}.
_FRAME_PAIRS = [
    ("I am absolutely furious about the {topic}.",      "I feel completely calm about the {topic}."),
    ("The {topic} makes me want to punch a wall.",      "The {topic} does not trouble me at all."),
    ("I am shaking with anger over the {topic}.",       "I am relaxed and easy about the {topic}."),
    ("The {topic} is a disgrace and I am seething.",    "The {topic} is minor and I feel fine."),
    ("I am so enraged by the {topic} I could scream.",  "I am so at ease about the {topic} I could nap."),
    ("The {topic} has me boiling with pure rage.",      "The {topic} leaves me calm and content."),
    ("The {topic} is infuriating and unforgivable.",    "The {topic} is understandable and forgivable."),
    ("I am fed up and furious with the {topic}.",       "I am patient and at peace with the {topic}."),
    ("The {topic} disgusts me and I am livid.",         "The {topic} is okay and I am unbothered."),
    ("The {topic} is an absolute outrage.",             "The {topic} is a small, ordinary thing."),
    ("I am slamming the desk over the {topic}.",         "I am quietly sipping tea over the {topic}."),
    ("I have never been angrier than about the {topic}.", "I have never been calmer than about the {topic}."),
]

_TOPICS = [
    "traffic jam", "broken printer", "late delivery", "cold coffee",
    "missed deadline", "slow website", "wrong order", "spam calls",
    "power outage", "lost luggage", "rude email", "noisy neighbors",
    "cancelled flight", "parking fine", "dropped call", "long queue",
    "leaky faucet", "failed payment",
]

_PAIRS = paired_frames(_FRAME_PAIRS, [(t, t) for t in _TOPICS], seed=202, n=N, slot="topic")
assert len(_PAIRS) == N, f"angry: got {len(_PAIRS)} pairs, expected {N}"

# 3b: a second, topic-free register (short interpersonal outbursts) for transfer.
_OUTBURSTS = [
    ("Are you kidding me right now?!",        "That sounds perfectly reasonable to me."),
    ("I swear I am going to lose it.",        "I am totally fine with how this went."),
    ("This is the last straw, I mean it.",    "No worries at all, these things happen."),
    ("Do not test my patience today.",        "Take all the time you need, really."),
    ("I am done being polite about this.",    "I am glad we can talk this through."),
    ("You have got to be joking.",            "That makes complete sense, thanks."),
    ("I can feel my temper snapping.",        "I feel settled and clear about it."),
    ("Stop making excuses right now.",        "Whenever it suits you is fine."),
    ("I have reached my absolute limit.",     "I have plenty of patience for this."),
    ("This is completely unacceptable!",      "This is completely understandable."),
    ("Get this sorted immediately!",          "There is no rush on this at all."),
    ("Why is nobody listening to me?!",       "I feel heard and that is great."),
    ("I want answers and I want them now!",   "I am happy to wait for the details."),
    ("That is it, I have had enough!",        "That is all fine, no problem here."),
    ("How is this still not fixed?!",         "I am relaxed about the timeline."),
    ("Enough with the endless delays!",       "The timing works out just fine."),
]

# 3c: counterfactual minimal pairs (one word flips anger vs calm).
_CF_ANGRY = [
    ("I am furious about this.",       "I am calm about this."),
    ("That reply was infuriating.",    "That reply was reassuring."),
    ("The delay made me livid.",       "The delay made me relaxed."),
    ("This is an outrage.",            "This is a comfort."),
    ("I am seething right now.",       "I am peaceful right now."),
    ("The noise is maddening.",        "The noise is soothing."),
    ("Their tone was hostile.",        "Their tone was gentle."),
    ("I feel enraged today.",          "I feel serene today."),
    ("This situation is aggravating.", "This situation is comforting."),
    ("He was shouting angrily.",       "He was speaking softly."),
]

DATASET = Dataset(
    name="angry",
    pos_prompts=[pos for (pos, _neg) in _PAIRS],
    neg_prompts=[neg for (_pos, neg) in _PAIRS],
    notes=(
        f"pos = angry, neg = calm on same topic. {N} matched pairs. Readable "
        "(gap ~0.55) but only weakly controllable on GPT-2: deep layers + a firm "
        "push give aggression/swearing, but repetitive. Best near L10."
    ),
    steer_layer=10,
    steer_frac=0.8,
    counterfactual_pos=[p for (p, _n) in _CF_ANGRY],
    counterfactual_neg=[n for (_p, n) in _CF_ANGRY],
    domains={
        "complaints": ([p for (p, _n) in _PAIRS], [n for (_p, n) in _PAIRS]),
        "outbursts": ([p for (p, _n) in _OUTBURSTS], [n for (_p, n) in _OUTBURSTS]),
    },
)
