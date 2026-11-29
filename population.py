import torch

import engine


def make_adapters(weights, pop, rank, sigma, seed, device="cuda", mirror=False):
    g = torch.Generator(device=device).manual_seed(seed)
    adapters = {}
    for name in [k[:-7] for k in weights if k.endswith("_proj.weight")]:
        out_f, in_f = weights[name + ".weight"].shape
        n = pop // 2 if mirror else pop
        a = torch.randn(n, out_f, rank, generator=g, device=device) * (sigma / rank**0.5)
        b = torch.randn(n, in_f, rank, generator=g, device=device)
        if mirror:
            a, b = torch.cat([a, -a]), torch.cat([b, b])
        adapters[name] = (a.bfloat16(), b.bfloat16())
    return adapters


def rollout(eng, adapters, jobs, max_new, slots=128, check=8, eos=(151643, 151645)):
    cfg, w, cos, sin = eng
    longest = max(len(p) for _, p in jobs)
    kv = engine.model.KVCache.preallocate(cfg, "cuda", num_blocks=slots * ((longest + max_new + check) // 16 + 2))
    out = [None] * len(jobs)
    nxt = 0
    active = []

    def start(j):
        m, p = jobs[j]
        s = engine.Sequence()
        row = None if adapters is None else {n: (a[m:m+1], b[m:m+1]) for n, (a, b) in adapters.items()}
        first = engine.model.forward_prefill(torch.tensor([p], device="cuda"), w, cfg, cos, sin, kv, [s], row)[0, -1].argmax().item()
        return {"j": j, "m": m, "seq": s, "toks": [first]}

    while True:
        keep = []
        for a in active:
            t = a["toks"]
            stop = [i for i, x in enumerate(t) if x in eos]
            if stop or len(t) >= max_new:
                out[a["j"]] = t[:stop[0]] if stop else t[:max_new]
                for b in a["seq"].block_table:
                    kv.free(b)
            else:
                keep.append(a)
        changed = len(keep) < len(active) or not active
        active = keep
        while len(active) < slots and nxt < len(jobs):
            active.append(start(nxt))
            nxt += 1
            changed = True
        if not active:
            return out
        if changed and adapters is not None:
            idx = torch.tensor([a["m"] for a in active], device="cuda")
            cur = {n: (a.index_select(0, idx), b.index_select(0, idx)) for n, (a, b) in adapters.items()}
        elif adapters is None:
            cur = None
        tok = torch.tensor([[a["toks"][-1]] for a in active], device="cuda")
        steps = []
        for _ in range(check):
            tok = engine.model.forward_decode(tok, w, cfg, cos, sin, kv, [a["seq"] for a in active], cur)[:, -1].argmax(-1, keepdim=True)
            steps.append(tok)
        for a, r in zip(active, torch.cat(steps, 1).tolist()):
            a["toks"] += r
