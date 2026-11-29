import json
import os
import random
import subprocess
import sys
import time
import torch
from transformers import AutoTokenizer

import engine
import paper
from population import make_adapters, rollout

LR, STEPS, RUN = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
POP, PUZZLES, SIGMA, MAX_NEW, SLOTS = 32, 32, 1e-3, 1024, int(sys.argv[4]) if len(sys.argv) > 4 else 64
PATH = engine.model.qwen1_5_snapshot_path

eng = engine.load(PATH)
weights = eng[1]
tok = AutoTokenizer.from_pretrained(PATH)
names = [k[:-7] for k in weights if k.endswith("_proj.weight")]
master = {k: weights[k + ".weight"].float().cpu() for k in names}


def score(adapters, pop, items):
    jobs = [(k, paper.prompt(tok, c)) for k in range(pop) for c, _, _ in items]
    outs = rollout(eng, adapters, jobs, MAX_NEW, slots=SLOTS)
    r = [paper.reward(tok.decode(o, skip_special_tokens=True), *items[i % len(items)][1:]) for i, o in enumerate(outs)]
    return torch.tensor(r).view(pop, len(items)).mean(1)


def evaluate(step, n=256):
    return score(None, 1, paper.TEST[:n])[0].item()


def update(adapters, f):
    z = ((f - f.mean()) / (f.std() + 1e-8)).cuda()
    for k, (a, b) in adapters.items():
        master[k] += (torch.einsum("n,nor,nir->oi", z, a.float(), b.float()) * (LR / (len(f) * SIGMA**2))).cpu()
        weights[k + ".weight"].copy_(master[k])


def gpu():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm", "--format=csv,noheader"], text=True).strip()


print(f"paper countdown  pop {POP}  puzzles/step {PUZZLES}  sigma {SIGMA}  lr {LR}  slots {SLOTS}")
ckpt = f"runs/{RUN}_steps.jsonl"
start = 1
if os.path.exists(ckpt):
    for line in open(ckpt):
        rec = json.loads(line)
        update(make_adapters(weights, POP, 1, SIGMA, seed=rec["step"], mirror=True), torch.tensor(rec["f"]))
        start = rec["step"] + 1
    print(f"resumed: replayed {start - 1} steps")
print(f"step {start - 1}  val accuracy {evaluate(start - 1):.3f}", flush=True)
for step in range(start, STEPS + 1):
    t0 = time.time()
    puzzles = random.Random(1_000_000 + step).sample(paper.TRAIN, PUZZLES)
    adapters = make_adapters(weights, POP, 1, SIGMA, seed=step, mirror=True)
    f = score(adapters, POP, puzzles)
    update(adapters, f)
    with open(ckpt, "a") as fh:
        fh.write(json.dumps({"step": step, "f": f.tolist()}) + "\n")
    print(f"step {step}  mean fitness {f.mean():.3f}  best {f.max():.3f}  {time.time() - t0:.1f}s  gpu {gpu()}  mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    if step % 10 == 0:
        print(f"step {step}  val accuracy {evaluate(step):.3f}", flush=True)

print(f"final test accuracy {score(None, 1, paper.TEST)[0].item():.3f} on {len(paper.TEST)}", flush=True)
