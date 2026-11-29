import json
import sys
import time
import torch
from transformers import AutoTokenizer

import engine
import paper
from population import make_adapters, rollout

RUN, UPTO, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2000
PATH = engine.model.qwen1_5_snapshot_path
eng = engine.load(PATH)
tok = AutoTokenizer.from_pretrained(PATH)
weights = eng[1]
names = [k[:-7] for k in weights if k.endswith("_proj.weight")]
master = {k: weights[k + ".weight"].float().cpu() for k in names}
if RUN != "base":
    for line in open(f"runs/{RUN}_steps.jsonl"):
        rec = json.loads(line)
        if rec["step"] > UPTO:
            break
        f = torch.tensor(rec["f"])
        z = ((f - f.mean()) / (f.std() + 1e-8)).cuda()
        for k, (a, b) in make_adapters(weights, 32, 1, 1e-3, seed=rec["step"], mirror=True).items():
            master[k] += (torch.einsum("n,nor,nir->oi", z, a.float(), b.float()) * (5e-7 / (len(f) * 1e-3**2))).cpu()
    for k in names:
        weights[k + ".weight"].copy_(master[k])
test = paper.TEST[:N]
t0 = time.time()
outs = rollout(eng, None, [(0, paper.prompt(tok, c)) for c, _, _ in test], 1024, slots=64)
rows = [(c, n, t, tok.decode(o, skip_special_tokens=True), len(o)) for o, (c, n, t) in zip(outs, test)]
acc = sum(paper.correct(r[3], r[1], r[2]) for r in rows) / len(rows)
json.dump(rows, open(f"runs/paper_{RUN}_{UPTO}.json", "w"))
print(f"{RUN} step {UPTO}: {acc:.3f} on {len(rows)}  ({time.time() - t0:.0f}s, mean len {sum(r[4] for r in rows) / len(rows):.0f} tok, at cap {sum(r[4] >= 1024 for r in rows) / len(rows):.2f})")
