# EGGROLL: evolution strategies fine-tuning on a laptop GPU

Fine-tuning Qwen2.5-1.5B-Instruct to solve Countdown puzzles with evolution strategies (ES) instead of backprop, on a single 8 GB laptop GPU.

All the text generation runs on [llm_engine](../llm_engine), a from-scratch inference engine written in PyTorch (own forward pass, paged KV cache, continuous batching).

**Result:** 1.8% → 19.2% on the 2000-puzzle test set from Qiu et al. (2025), using about 3% of their training budget.

## The idea

Evolution strategies don't use gradients. Each step, you:

1. Make a "population" of slightly tweaked copies of the model (random noise added to the weights).
2. Have each copy try some puzzles and score it.
3. Move the real weights toward the tweaks that scored well and away from the ones that scored badly.

Since it's just generating text and scoring it, it's mostly an inference problem. The catch is that every population member has different weights, so normally you'd have to run them one at a time.

[EGGROLL](https://arxiv.org/abs/2511.16652) (Sarkar et al.) fixes this by making each tweak low-rank: instead of a full noise matrix, each member gets `a · bᵀ` on top of the shared weights. That's the same shape as a LoRA adapter, so a population of 32 models looks like serving 32 LoRA adapters at once. One shared copy of the weights, plus a tiny extra matmul per request.

## How it works here

- **Per-member tweaks:** each answer in the batch carries its member's `(a, b)` pair, so every projection (q, k, v, o, gate, up, down) computes `x Wᵀ + (x b) aᵀ` for that row.
- **Batched rollouts:** `population.py` runs all `members × puzzles` answers together with continuous batching. When an answer finishes, its slot gets refilled with the next job, which might belong to a different member. The adapters for the batch get re-gathered whenever the set of running jobs changes.
- **Mirrored pairs:** each noise sample is tried as both `+ε` and `−ε`. This cancels out a lot of luck in the scores and made training much more stable.
- **Update:** scores are z-scored across the population, and the weights move by `lr / (N σ²) · Σ zᵢ aᵢ bᵢᵀ`. A master fp32 copy of the weights lives on the CPU, and the bf16 GPU copy gets refreshed after each step.
- **Checkpoints are tiny:** each step only saves its seed and the population's scores. Replaying those regenerates the exact same noise and gives back the trained model, so there's no need to save weights.

## Setup

This project uses the Countdown setup from Qiu et al., ["Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning"](https://arxiv.org/abs/2509.24372), so the numbers can be compared directly:

- Their dataset: train on the first 200 puzzles, test on the last 2000 (3–4 numbers each, no overlap).
- Their prompt, which asks for reasoning in `<think>` and the answer in `<answer>`, with greedy decoding and up to 1024 new tokens.
- Their grading: 1 point if the final answer uses each number exactly once and hits the target, otherwise 0.
- σ = 0.001 and the same effective step size as theirs.

What's different is the budget. They ran 500 steps × 30 members × all 200 puzzles. This project ran 100 steps × 32 members × 32 random puzzles per step, which took 10.4 hours.

## Results

| | Test accuracy (2000 puzzles) | Answers generated in training |
|---|---|---|
| Paper, untrained | 0.7% | – |
| Paper, best GRPO | 31.0% | ~3M |
| Paper, ES | 37.3% | ~3M |
| **This project, untrained** | **1.8%** | – |
| **This project, EGGROLL** | **19.2%** | **~100k** |

Accuracy on the first 256 test puzzles, checked every 10 steps:

```
step    0   10   20   30   40   50   60   70   80   90   100
acc   2.3  7.0 10.9 15.6 16.8 19.1 20.7 21.9 21.1 22.7  22.3  (%)
```

It was still slowly improving at the end, so a longer run would probably go higher.

**What it actually learned:** almost all of the gain is on the easier puzzles. It solves 38% of the 3-number puzzles but only 2.4% of the 4-number ones, and about 97% of its correct answers only use `+` and `−`. So it mostly got good at trying addition and subtraction combinations. It didn't really learn to search through harder problems.

## Speed

Same 128 answers (32 members × 4 puzzles), each forced to 256 tokens (`bench_pop.py`):

| | Tokens/s |
|---|---|
| Plain batch, no adapters | 2287 |
| 32 members in one batch | 1802 (79% of plain) |
| 32 members one at a time | 189 |

So running 32 different models together costs about 21% compared to running one model, and it's 9.5× faster than running them separately. Without batching, the 10-hour run would have taken about 4 days.

## Files

| File | What it does |
|---|---|
| `engine.py` | Imports `../llm_engine` and loads the model |
| `population.py` | Low-rank noise and the batched rollout loop |
| `paper.py` | Paper dataset, prompt, and grader |
| `train_paper.py` | Main training script: `python train_paper.py 5e-7 100 p15 96` |
| `eval_paper.py` | Rebuilds a model from its saved seeds and tests it on the 2000 puzzles |
| `bench_pop.py` | Speed comparison |
