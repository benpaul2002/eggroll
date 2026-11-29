# EGGROLL: evolution strategies fine-tuning on a laptop GPU

Fine-tuning Qwen2.5-1.5B-Instruct to solve Countdown puzzles without backprop, on a single 8 GB laptop GPU.

This project is an attempt to reproduce the Countdown results from Qiu et al., ["Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning"](https://arxiv.org/abs/2509.24372), on a laptop, using the low-rank trick from [EGGROLL](https://arxiv.org/abs/2511.16652) to make it fit.

All the text generation runs on [llm_engine](https://github.com/benpaul2002/llm-engine), an inference engine I wrote in PyTorch.

**Result:** 1.8% → 19.2% on the 2000-puzzle test set, using about 3% of their training budget.

## The idea

Evolution strategies don't use gradients. Each step, you:

1. Make a "population" of slightly tweaked copies of the model (random noise added to the weights).
2. Have each copy try some puzzles and score it.
3. Move the real weights toward the tweaks that scored well and away from the ones that scored badly.

Every population member has slightly different weights, which would usually mean having multiple copies of the model. This wouldn't fit in memory and is also a huge waste since most of the weights are similar, except for the small tweaks. Eggroll fixes this by having each member share a copy of the weights and then having each member add their small tweaks in the form of two vectors - `a` and `b`. Adding `a bᵀ` to the shared weights `W` gives the correct weights for each member: `W + a bᵀ`.

## Setup

Same dataset, prompt, grading, and hyperparameters as the paper, so the numbers can be compared directly. The only difference is that I do 100 steps × 32 members × 32 puzzles per step (10.4 hours), versus their 500 steps × 30 members × 200 puzzles.

## Results

| | Test accuracy (2000 puzzles) |
|---|---|
| Paper, untrained | 0.7% |
| Paper, best GRPO | 31.0% |
| Paper, ES | 37.3% |
| **This project, untrained** | **1.8%** |
| **This project, EGGROLL** | **19.2%** |

The paper's runs generated about 3M answers during training, while this one generated about 100k, roughly 30× less.

## Speed

Running all 32 members in one batch reaches 79% of the speed of a single plain model (1802 vs 2287 tokens/s), and is 9.5× faster than running them one at a time. Without it, the 10-hour run would have taken about 4 days.
