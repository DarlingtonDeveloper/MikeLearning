"""chinese: pos = Chinese-language sentences, neg = matched English.

200 matched pairs: each pair is the same sentence frame in Chinese vs English
with a translated noun in the {noun} slot, so the concept is *language*, not
topic. Probe gap should be very large (script/language is among the most linearly
separable signals in the residual stream); steering pushes toward Chinese tokens.

Caveat (documented, not a bug): Chinese sentences use far fewer *characters* than
their English twins, so the length-leakage diagnostic will read HIGH for this
behavior. That's intrinsic -- for "language", character count and the concept are
genuinely entangled, unlike sentiment/anger where length is a removable confound.
Also, GPT-2's tokenizer is English-centric, so steered output is often
romanized/broken CJK; a multilingual model (Llama-3.1 / gemma-2) is cleaner.
"""

from .schema import Dataset
from .generators import paired_frames

N = 200

# (chinese_template, english_template) sharing a {noun} slot.
_FRAME_PAIRS = [
    ("我很喜欢这个{noun}。",          "I really like this {noun}."),
    ("这个{noun}非常好。",            "This {noun} is very good."),
    ("我们明天去看那个{noun}。",      "We will go see that {noun} tomorrow."),
    ("他昨天买了一个{noun}。",        "He bought a {noun} yesterday."),
    ("那个{noun}就在桌子上。",        "That {noun} is right on the table."),
    ("我想了解更多关于{noun}的事。",  "I want to learn more about the {noun}."),
    ("这里的{noun}很有名。",          "The {noun} here is very famous."),
    ("请你给我看看这个{noun}。",      "Please show me this {noun}."),
    ("她正在描述那个{noun}。",        "She is describing that {noun}."),
    ("每个人都在谈论这个{noun}。",    "Everyone is talking about this {noun}."),
    ("我在书里读到过这个{noun}。",    "I read about this {noun} in a book."),
    ("这个{noun}比我想的更大。",      "This {noun} is bigger than I thought."),
]

# (chinese_noun, english_noun)
_NOUN_PAIRS = [
    ("书", "book"), ("电影", "movie"), ("茶", "tea"), ("公园", "park"),
    ("餐厅", "restaurant"), ("火车", "train"), ("花园", "garden"), ("城市", "city"),
    ("老师", "teacher"), ("河", "river"), ("山", "mountain"), ("水果", "fruit"),
    ("房子", "house"), ("故事", "story"), ("朋友", "friend"), ("照片", "photo"),
    ("桥", "bridge"), ("学校", "school"), ("医院", "hospital"), ("商店", "shop"),
    ("湖", "lake"), ("森林", "forest"), ("岛", "island"), ("广场", "square"),
]

_PAIRS = paired_frames(_FRAME_PAIRS, _NOUN_PAIRS, seed=303, n=N, slot="noun")
assert len(_PAIRS) == N, f"chinese: got {len(_PAIRS)} pairs, expected {N}"

# 3b: a second domain -- questions (a different sentence type) -- for transfer.
# The concept is *language*, so a genuine language direction should transfer
# across sentence types even though the surface forms differ.
_QUESTIONS = [
    ("你今天感觉怎么样？", "How are you feeling today?"),
    ("我们几点开始开会？", "What time does the meeting start?"),
    ("这附近有好的餐厅吗？", "Is there a good restaurant nearby?"),
    ("你能帮我一个忙吗？", "Could you do me a favor?"),
    ("图书馆在哪个方向？", "Which way is the library?"),
    ("这个多少钱？", "How much does this cost?"),
    ("下一班火车什么时候？", "When is the next train?"),
    ("我可以坐这里吗？", "May I sit here?"),
    ("你最喜欢哪个季节？", "Which season do you like best?"),
    ("会议改到明天了吗？", "Was the meeting moved to tomorrow?"),
    ("你吃过午饭了吗？", "Have you had lunch yet?"),
    ("这条路通向哪里？", "Where does this road lead?"),
    ("你需要我做什么？", "What do you need me to do?"),
    ("周末你有空吗？", "Are you free this weekend?"),
    ("这个用中文怎么说？", "How do you say this in Chinese?"),
    ("你从哪个城市来？", "Which city are you from?"),
]

DATASET = Dataset(
    name="chinese",
    pos_prompts=[pos for (pos, _neg) in _PAIRS],
    neg_prompts=[neg for (_pos, neg) in _PAIRS],
    notes=(
        f"pos = Chinese, neg = matched English. {N} matched pairs. Very large gap; "
        "steer -> Chinese tokens. NOTE: length diagnostic reads high (Chinese is "
        "character-denser) -- intrinsic to the language concept."
    ),
    steer_layer=6,
    steer_frac=1.0,
    domains={
        "statements": ([p for (p, _n) in _PAIRS], [n for (_p, n) in _PAIRS]),
        "questions": ([zh for (zh, _en) in _QUESTIONS], [en for (_zh, en) in _QUESTIONS]),
    },
)
