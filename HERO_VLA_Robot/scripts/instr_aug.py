"""Instruction augmentation for the bottle task: same episodes, many phrasings.

The real demos only carry three sentences ("put the leftmost/middle/rightmost bottle in
the box"), so a model trained on them breaks on other wordings (sim probe: 0-8% for longer
sentences, other position words or Korean). Here every training sample gets its task
replaced, at load time, by a random phrasing of the same target (English + Korean).

TRAIN templates are used for training. TEST templates are never trained on; they measure
generalisation to unseen phrasings (scripts/eval_language.py).

Used by scripts/train_aug.py (monkeypatches LeRobotDataset before lerobot-train runs).
"""
from __future__ import annotations

import os
import random
import re

SLOTS = ("leftmost", "middle", "rightmost")
# per slot: superlative / plain adjective / "on the ..." phrase / Korean
W = {
    "leftmost":  {"sup": "leftmost",  "adj": "left",   "side": "on the left",  "ko": "왼쪽",   "ko2": "맨 왼쪽"},
    "middle":    {"sup": "middle",    "adj": "middle", "side": "in the middle", "ko": "가운데", "ko2": "중간"},
    "rightmost": {"sup": "rightmost", "adj": "right",  "side": "on the right", "ko": "오른쪽", "ko2": "맨 오른쪽"},
}

TRAIN = [
    "put the {sup} bottle in the box",            # original sentence
    "place the {sup} bottle into the box",
    "pick up the {sup} bottle and put it in the box",
    "put the bottle {side} in the box",
    "move the {adj} bottle to the box",
    "grab the bottle {side} and drop it in the box",
    "{sup} bottle",
    "bring me the {sup} bottle",
    "can you put the {adj} one in the box?",
    "take the {adj} bottle and place it in the container",
    "put the {adj} bottle in the bin",
    "Put the {sup} bottle in the box.",
    "{ko} 병을 상자에 넣어줘",
    "{ko2} 병 넣어",
    "{ko}에 있는 병을 박스에 담아줘",
    "{ko} 거 상자에 넣어",
]
TEST = [
    "drop the {sup} bottle into the box",
    "could you move the bottle {side} into the box please",
    "the {adj} bottle goes in the box",
    "{adj} one",
    "{ko} 병을 집어서 박스에 놓아줘",
    "{ko2}에 있는 거 넣어줄래",
]

# Medicine names (demo site, demo/web/config.json: left = blood pressure, middle = diabetes,
# right = painkiller). Only used when INSTR_AUG_MED=1 (sim demo model); the real robot keeps TRAIN.
MED = {
    "leftmost":  {"med": "blood pressure medicine", "med2": "amlodipine", "medko": "혈압약", "medko2": "혈압"},
    "middle":    {"med": "diabetes medicine", "med2": "metformin", "medko": "당뇨약", "medko2": "당뇨"},
    "rightmost": {"med": "painkiller", "med2": "tylenol", "medko": "해열진통제", "medko2": "타이레놀"},
}
for _s in MED:
    W[_s].update(MED[_s])
MED_TRAIN = [
    "bring me the {med}",
    "put the {med} in the box",
    "I need my {med}",
    "give me the {med2}",
    "{medko} 주세요",
    "{medko} 상자에 넣어줘",
    "{medko2} 약 가져다줘",
]
MED_TEST = [
    "can I have the {med2} please",
    "it's time for my {med}",
    "{medko2} 약 좀 챙겨줘",
    "{medko} 먹을 시간이야",
]

# v2 (INSTR_AUG_V2=1): many more phrasings, mostly Korean speech styles and other sentence shapes.
# TEST / MED_TEST sentences are still excluded (checked in eval: assert no overlap).
TRAIN_V2 = [
    "put the {adj} bottle into the box", "drop the {adj} bottle in the box", "move the bottle {side} to the box",
    "the {sup} bottle, please", "please put the {sup} bottle in the box", "could you put the {adj} bottle in the box",
    "would you pick up the bottle {side}", "I want the {adj} bottle in the box", "the bottle {side} should go in the box",
    "{adj} bottle please", "the {adj} one please", "get the {adj} bottle", "pick the {sup} one",
    "place the bottle {side} in the box", "store the {adj} bottle in the box", "put away the {adj} bottle",
    "lift the {adj} bottle and put it in the box", "the {sup} bottle needs to go in the box", "hand me the {adj} bottle",
    "fetch the bottle {side}", "take the {sup} bottle", "{adj}", "{sup}", "please move the {adj} bottle into the box",
    "can you grab the {adj} one", "pick up the bottle {side}", "I'd like the {adj} bottle", "{sup} one please",
    "{ko} 병 집어줘", "{ko} 병 줘", "{ko2} 병을 박스에 넣어줄래?", "{ko} 병 좀 넣어줄래", "{ko}에 있는 병 넣어줘",
    "{ko2} 거 집어서 상자에 넣어줘", "{ko} 병을 들어서 상자에 넣어", "{ko} 병 상자에 놓아줘", "{ko} 병을 박스로 옮겨줘",
    "{ko2} 병 가져다줘", "{ko} 거 줘", "{ko}", "{ko} 병", "{ko} 병을 담아줘", "{ko2}에 놓인 병 챙겨줘",
    "{ko} 병 좀 줄래?", "{ko2} 병을 집어 줘", "{ko}에 있는 걸 박스에 넣어주세요", "{ko} 병 넣어주세요",
    "{ko} 병을 상자 안에 넣어", "{ko2} 거 줄래", "{ko} 병 옮겨 놓아", "{ko} 것 좀 박스에 넣어 줄래요?",
]
MED_TRAIN_V2 = [
    "{med}", "{med2}", "{medko}", "{medko2} 약", "give me my {med}", "I'd like the {med2}", "please bring the {med2}",
    "I have to take my {med}", "put the {med2} in the box", "{med2} please", "time to take the {med2}",
    "I need the {med2} now", "{medko} 좀 줘", "{medko} 챙겨줘", "{medko2} 약 주세요", "{medko2} 약 먹어야 해",
    "{medko} 가져다 줄래?", "{medko} 꺼내줘", "{medko} 먹을래", "{medko2} 약 상자에 넣어줘", "{medko} 좀 가져와",
]

P_ORIGINAL = float(os.environ.get("INSTR_AUG_P_ORIG", 0.25))  # keep the exact training sentence this often
_PAT = re.compile(r"^(\[human\] )?put the (leftmost|middle|rightmost) bottle in the box$")


def render(template: str, slot: str) -> str:
    return template.format(**W[slot])


def train_templates(med: bool = False, v2: bool = False) -> list[str]:
    t = TRAIN[1:] + (MED_TRAIN if med else [])
    if v2:
        t += TRAIN_V2 + (MED_TRAIN_V2 if med else [])
    return t


def augment(task: str, rng: random.Random = random, med: bool = False, v2: bool = False) -> str:
    """Random TRAIN phrasing for a canonical task; other tasks are returned unchanged."""
    m = _PAT.match(task)
    if not m or rng.random() < P_ORIGINAL:
        return task
    return (m.group(1) or "") + render(rng.choice(train_templates(med, v2)), m.group(2))


def patch_lerobot_dataset(med: bool = False, v2: bool = False):
    from lerobot.datasets import LeRobotDataset

    get1, getn = LeRobotDataset.__getitem__, LeRobotDataset.__getitems__

    def _fix(item):
        if isinstance(item, dict) and isinstance(item.get("task"), str):
            item["task"] = augment(item["task"], med=med, v2=v2)
        return item

    def __getitem__(self, idx):
        out = get1(self, idx)
        return [_fix(x) for x in out] if isinstance(out, list) else _fix(out)

    def __getitems__(self, indices):
        return [_fix(x) for x in getn(self, indices)]

    LeRobotDataset.__getitem__ = __getitem__
    LeRobotDataset.__getitems__ = __getitems__
