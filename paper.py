import json
import os
import re

DATA = json.load(open(os.path.join(os.path.dirname(__file__), "data/countdown.json")))
TRAIN = [(d["context"], d["numbers"], float(d["target"])) for d in DATA[:200]]
TEST = [(d["context"], d["numbers"], float(d["target"])) for d in DATA[-2000:]]


def prompt(tok, context):
    return tok(context).input_ids


def correct(text, nums, target):
    m = re.findall(r"<answer>(.*?)<\/answer>", text, re.DOTALL)
    if target != int(target) or not m or not re.match(r"^[0-9+\-*/() ]+$", m[-1]):
        return 0.0
    if sorted(int(n) for n in re.findall(r"\d+", m[-1])) != sorted(nums):
        return 0.0
    try:
        return float(abs(eval(m[-1], {"__builtins__": None}, {}) - target) < 1e-5)
    except Exception:
        return 0.0


def reward(text, nums, target):
    return correct(text, nums, target)
