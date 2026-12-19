# Computational Continuity

**Can a cheap replacement preserve the way Qwen responds to an intervention?**

[ComputationalPathAtlas](https://github.com/anttiluode/ComputationalPathAtlas) reported 0% for the raw past-tense vector at block 21 and 88% after transporting it from block 18. The intervening blocks still ran. Here we also replace blocks 19, 20 and 21 together and ask whether past tense survives. [CircuitTrace](https://github.com/anttiluode/CircuitTrace) is the companion instrument for manual ablations.

**Status** • Pipeline tested on random tiny Qwen3. Real Qwen3-1.7B results pending. The historical numbers above come from a different run and calibration corpus.

## Run on Windows

Use your CUDA PyTorch environment with Python 3.13. Install a matching [PyTorch build](https://pytorch.org/get-started/locally/) first if needed. The default model uses the same pinned revision as ComputationalPathAtlas and downloads on first use unless already cached. CUDA uses BF16 and CPU uses FP32.

~~~bat
python3.13 -m pip install -r requirements.txt
python3.13 experiment.py
~~~

Open the printed **runs/.../report.html**. The report is self-contained and updates on disk after each operation. Refresh to see new results. Its adjacent results.json includes settings, calibration counts, measurements and every held-out trial. The browser never needs a server. Generated runs are git-ignored by default.

| Experiment | Command |
|---|---|
| First look, past tense only | python3.13 experiment.py --ops past |
| Capital across the earlier boundary | python3.13 experiment.py --source 17 --dest 20 --ops capital |
| Isolate block 20 | python3.13 experiment.py --source 19 --dest 20 |
| Lower peak activation memory | python3.13 experiment.py --batch 2 |
| No download, random test model | python3.13 experiment.py --tiny |
| Tests | python3.13 -m unittest -v |

Endpoints refer to states **after** zero-based blocks. The experiment uses one dense Qwen3 with full causal attention. The default source is 18 and destination 21. Use --rank 4, 16, 32 or 64 and --probes 4 to control intervention sampling per calibration text. A different --seed changes the splits, demonstrations and probes. A local checkpoint directory can be passed via --model.

## Two different tests

1. **Move the vector.** Run the intact network to the destination and intervene there. Compare adding the raw source vector, its transport by a centered ordinary-text ridge map, the destination's own mean vector, and the individual item's few-shot minus bare state. The last condition is an oracle diagnostic and cannot be deployed on unknown items.
2. **Replace the span.** Add the same source vector at the final prompt position and run each candidate on every position, with and without that vector. Compare the change in destination state and the final distribution. The intact arm shows whether the intervention worked in the first place.

The data and family split are adapted from ComputationalPathAtlas. For each task, the source vector averages five-example minus bare states across correctly answered fit items, falling back to all fit items when fewer than four succeed. Demonstrations use only fit families. Evaluation uses disjoint families. The bridge never fits on these task vectors. The six relations are past tense, opposite, capital, female, young and kind.

## What changes in the model

At each ordinary calibration token, x enters the span and y leaves it. A rank-r bridge gives x + xUV. Both low-rank fits use reduced-rank ridge regression. No base weights change.

| Path | Fit or intervention |
|---|---|
| intact / bypass | Original span / identity |
| ridge | Predict y minus x |
| response | Same state fit plus paired finite differences of the span update |
| shuffled | Same extra inputs, but cyclically shift the update targets by one probe |
| random1–3 | Random signed permutations of ridge output coordinates, preserving every update norm in exact arithmetic |
| rotation | Full orthogonal Procrustes map, a higher-capacity comparator |
| skew | Identity plus the skew part of a half-rank ridge factorization |

For response fitting, perturb the last position in each ordinary text along random unit directions by ±5% of its state norm. Measure the actual rounded input and output differences. Rescale by the inverse relative step and weight the probe and state groups equally by row count. This approximates a local derivative at one token. All replacements operate independently per token and cannot reproduce general cross-token attention. No full Jacobian is formed.

## How to read a result

Start with the intact and bare scores. The primary comparison is **response vs ridge and shuffled at the same rank**. Look for higher target lift and more response-only wins than ridge-only wins on held-out families, alongside comparable neutral KL. Inspect the disagreements. A better cosine alone does not establish practical recovery. Repeat across seeds and check that shared families or easy first tokens do not dominate.

- **With pulse / Bare** measure first answer token accuracy. Multi-token words may share prefixes. Lift is the change in target log probability in nats.
- **Cosine / relative error** compare each induced displacement to the intact displacement. Near-zero displacements make these metrics unstable.
- **Neutral KL / top-1 kept** compare the intact and modified next-token distributions at the final position of separate ordinary prompts. KL uses intact as reference.
- **Suffix ms** is the median of five synchronized passes after one warm-up, from a cached source state through the output head on one short prompt. It excludes earlier blocks and training. It is not end-to-end generation speed.

This first study tests single operations and state transport. It does not demonstrate chained silent reasoning, export a smaller checkpoint, or measure permanent memory savings. Calibration uses short ordinary prompts without generated continuations, so this is a new test rather than a numerical reproduction of the Atlas.
