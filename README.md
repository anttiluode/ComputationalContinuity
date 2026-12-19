# Computational Continuity

**Can a cheap replacement preserve the way Qwen responds to an intervention?**

[ComputationalPathAtlas](https://github.com/anttiluode/ComputationalPathAtlas) reported 0% for the raw past-tense vector at block 21 and 88% after transporting it from block 18. The intervening blocks still ran. Here we also replace blocks 19, 20 and 21 together and ask whether past tense survives. [CircuitTrace](https://github.com/anttiluode/CircuitTrace) is the companion instrument for manual ablations.

**Status** • First real Qwen3-1.7B bridge run completed. The new [pulse transplant](#pulse-transplant--follow-the-instruction-becoming-answer-specific) experiment is ready for its pretrained run. The historical numbers above come from a different run and calibration corpus.

## New experiment

~~~bat
python3.13 transplant.py
~~~

See [Pulse transplant](#pulse-transplant--follow-the-instruction-becoming-answer-specific) for the controls and interpretation.

## Run the original bridge experiment on Windows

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

## Pulse transplant — follow the instruction becoming answer-specific

The first real bridge run, [20261219-112352](runs/20261219-112352/results.json), found 97/107 correct with the span intact, 36/107 with blocks 19–21 bypassed, 19/107 with a ridge replacement and 15/107 with a response-matched replacement. The calibration was small (620 tokens) and the response and shuffled controls were very similar. Those results do not settle whether a better response fit would help. The next experiment removes the bridge-fitting problem from the causal test.

~~~bat
python3.13 transplant.py
~~~

Open **runs/..._transplant/transplant.html**. The report shows a measured layer-by-layer curve of donor-specific effects, a boundary slider and individual donor/recipient pairs. Results are saved after each operation in transplant.json, summary.json (no per-item rows), and separate operation JSONs. Refresh the browser while the run progresses.

- Default: capital, past, opposite, kind; source after B18, destination after B21.
- Quick run: `python3.13 transplant.py --ops capital past`
- Inspect later layers: `python3.13 transplant.py --ops capital --dest 27 --no-cuts`
- No ablations: `python3.13 transplant.py --no-cuts`
- Smaller batches: `python3.13 transplant.py --batch 2`
- Random tiny-model test: `python3.13 transplant.py --tiny`

### How it works

The same mean instruction pulse (five-example state minus bare state) is learned from fit families for all test words of an operation. The pulse is added only at the last real prompt token after the source block. For each held-out item there are two native trajectories, one clean and one pulsed. At each subsequent block we save the state immediately after attention and after the full block. Subtract the clean final-position state from the pulsed final-position state to get the actual causal response. This is different from the few-shot-minus-bare vector at the destination, which compares different prompts.

Choose a donor from the held-out items with a different answer-token ID from the recipient. Choose an alternate donor whose answer differs from both when available. On two-class tasks (e.g. kind), use a separate item in the recipient answer class; if none exists, fall back to the own pulse and record it. If the held-out split contains only one answer token, skip that operation with an explicit reason. The assignments are fixed by seed and independent of model predictions. The recipient retains **all** its own clean context, then receives one of these changes only at the last position. The suffix runs normally.

| Arm | Transferred state |
|---|---|
| Bare | No change |
| Own | Recipient's own pulse-induced change; positive reconstruction control |
| Raw donor | Donor's actual pulse-induced change |
| Matched donor | Same donor change scaled to the recipient's own change norm |
| Other donor | Third item's pulse-induced change, norm-matched |
| Random | Fixed random direction per recipient, norm-matched at every boundary |

Report the rank and log probability of both answer tokens, vocabulary-wide top token, pairwise margin (donor log p minus recipient log p), and cosine between induced changes. The primary evidence for **donor specificity** is the matched donor's improvement in donor log p relative to both the own and other-donor controls, with the change in recipient log p reported separately. The source boundary should have nearly zero donor-specific effect because the input pulse is shared (BF16 rounding can cause small differences). The own-pulse transplant should reproduce the original pulsed run. All held-out pairs are included; do not select a layer or subset based solely on a successful-looking output. Full-word decoding is not evaluated here.

### Attention and MLP cuts

Each layer in the span is independently tested with attention, MLP or both updates zeroed for all positions. The whole span is also tested with those three cuts at all positions and at the final prompt position only. Native kernels execute with hooks, so these are causal ablations, not speed tests. At the end of the span, separate the four possibilities:

| Background residual at span end | Pulse difference at span end |
|---|---|
| Intact | Intact (the own-pulse reference) |
| Intact | Cut |
| Cut | Intact |
| Cut | Cut |

Only the pulse difference at the final position is exchanged. The rest of the selected background is preserved, including all earlier positions. Also score the clean cut without the pulse. If a mixed arm rescues performance, it suggests that the background or the induced change was contributing to the failure. Mixed states may be out of distribution, so a failed exchange cannot prove the other factor is irrelevant.

This experiment can locate a boundary at which a shared perturbation acquires transferable, item-specific information. It cannot by itself prove a lookup algorithm, a particular individual head's role, a universal instruction-to-answer boundary, or the absence of an operation elsewhere. Strong results should replicate across held-out families, alternative donor assignments and source depths. No neural weights change.

**Verification:** tiny Qwen3 pipeline and native-path regression tests (FP32 and BF16), including post-attention resume, norm-matched controls and causal cue-only ablation. Real pretrained pulse-transplant results pending.
