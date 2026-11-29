import time
import torch
from transformers import AutoTokenizer

import engine
import paper
from population import make_adapters, rollout

POP, PER, MAX_NEW = 32, 4, 256
PATH = engine.model.qwen1_5_snapshot_path
eng = engine.load(PATH)
tok = AutoTokenizer.from_pretrained(PATH)
prompts = [paper.prompt(tok, c) for c, _, _ in paper.TRAIN[:PER]]
jobs = [(k, prompts[i]) for k in range(POP) for i in range(PER)]
adapters = make_adapters(eng[1], POP, 1, 1e-3, seed=0, mirror=True)


def timed(fn):
    fn()
    torch.cuda.synchronize(); t0 = time.time()
    fn()
    torch.cuda.synchronize(); return time.time() - t0


plain = timed(lambda: rollout(eng, None, jobs, MAX_NEW, slots=len(jobs), eos=()))
pop = timed(lambda: rollout(eng, adapters, jobs, MAX_NEW, slots=len(jobs), eos=()))

seq = timed(lambda: [rollout(eng, None, [(0, p) for p in prompts], MAX_NEW, slots=PER, eos=()) for _ in range(POP)])
n = len(jobs) * MAX_NEW
print(f"{len(jobs)} sequences x {MAX_NEW} tokens")
print(f"plain batch, no adapters:      {n / plain:7.0f} tok/s")
print(f"32 members batched together:   {n / pop:7.0f} tok/s  ({plain / pop * 100:.0f}% of plain)")
print(f"32 members one after another:  {n / seq:7.0f} tok/s  ({pop and seq / pop:.1f}x slower than batched)")
