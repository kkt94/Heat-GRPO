# Heat-GRPO

Code for **Heat-GRPO**, a method for turning multi-rubric LLM-judge verdicts into GRPO training signals.

**Paper:** [Heat-GRPO: Heat-Kernel Group Relative Policy Optimization for Multi-Rubric Reinforcement Learning](https://openreview.net/forum?id=mbKUWCsPd2) (ICLR 2027)

When an LLM judge grades each response against many rubrics, the usual practice is to binarise every
verdict and sum the passes. Heat-GRPO keeps the judge margin `m = log p(YES) − log p(NO)` of every
rubric and scores a response by the probability that each rubric will be satisfied once the margin has
drifted over the remaining training horizon:

```
score_i = Σ_l |c_l| · Φ( m_il / σ_H ) / Σ_l max(c_l, 0)

  m_il   judge margin of response i on rubric l (top-20 log-probabilities, one output token)
  c_l    rubric weight from the benchmark (for c_l < 0 the judge probability is flipped)
  σ_H    bandwidth; with the annealed schedule σ_H = σ₁ · √(T − t)
  σ₁     per-step diffusion of judge margins, 0.4047 nats/√step for a Qwen3-32B judge
  T, t   total and current optimizer step
```

The scores of a group are normalised once, and the batch is scaled to unit standard deviation.
As `t → T`, `Φ(m/σ_H)` becomes the binary indicator `1[m > 0]`, so the annealed objective ends at the
binary rubric reward.

## Repository layout

```
heat_grpo/
  heat_advantage.py   Heat-GRPO advantage (annealed, static and linear schedules)
  rubric_judge.py     LLM-judge rubric grading shared by all methods
verl_patch/
  verl-e0031631-heat-grpo.patch
                      patch for verl commit e0031631: rubric reward manager, the Heat-GRPO and
                      rubric GDPO / GD2PO advantage estimators, and rollout robustness fixes
scripts/
  data/build_healthbench.py, build_beavertails.py, build_rar.py
  train.sh            training launcher for every method
```

## Setup

```bash
# verl with the patch
git clone https://github.com/volcengine/verl && cd verl
git checkout e003163181731412595257a72ec173071efb125f
git apply /path/to/heat-grpo/verl_patch/verl-e0031631-heat-grpo.patch
pip install -e .            # plus vLLM, as in the verl installation guide
```

The patch registers the reward manager `rubric_judge` and the advantage estimators
`heat`, `rubric_gdpo`, `rubric_gd2po`, `rubric_gdpo_renorm` and `rubric_gd2po_renorm`.
The trainer exposes its global step to Heat-GRPO, so the annealed schedule follows the true
training step, including after resuming from a checkpoint.

## Data

```bash
python scripts/data/build_healthbench.py data   # HealthBench (train) / HealthBench Hard (val)
python scripts/data/build_beavertails.py data   # BeaverTails prompts with 16 fixed rubrics
python scripts/data/build_rar.py data           # RaR-Science and RaR-Medicine
```

Every benchmark has 1,500 training and 611 validation prompts. RaR rubric weights follow the grade
prefix of each rubric (Essential, Important, Optional → +1, Pitfall → −1).

## Judge

The judge is served with vLLM under the model name `judge`:

```bash
vllm serve Qwen/Qwen3-32B --served-model-name judge --port 8013 --max-model-len 16384
```

Several endpoints can be given as a comma-separated list in `RUBRIC_JUDGE_URLS`; calls are spread
round-robin.

## Training

```bash
export VERL_DIR=/path/to/verl DATA_DIR=$PWD/data
export RUBRIC_JUDGE_URLS=http://127.0.0.1:8013/v1/chat/completions

# Heat-GRPO, annealed horizon
ARM=heat POLICY=Qwen/Qwen3-1.7B DATASET=rar_science SEED=0 bash scripts/train.sh

# Heat-GRPO with a fixed bandwidth (e.g. σ = σ₁ = 0.4047, or σ = σ₁·√T = 4.7541)
ARM=heat_static HEAT_FIXED_SIGMA=4.7541 POLICY=Qwen/Qwen3-1.7B DATASET=rar_science bash scripts/train.sh

# Baselines
ARM=grpo  POLICY=Qwen/Qwen3-1.7B DATASET=rar_science bash scripts/train.sh
ARM=gdpo  POLICY=Qwen/Qwen3-1.7B DATASET=rar_science bash scripts/train.sh
ARM=gd2po POLICY=Qwen/Qwen3-1.7B DATASET=rar_science bash scripts/train.sh
```

`DATASET` is one of `healthbench`, `beavertails`, `rar_science`, `rar_medicine`.
For 8B policies use more GPUs, e.g. `NGPU=4 TP=4`.

| ARM | estimator | score |
|---|---|---|
| `heat` | `heat` | `Φ(m/σ_H)`, `σ_H = σ₁√(T − t)` |
| `heat_static` | `heat` | `Φ(m/σ)`, fixed `σ = HEAT_FIXED_SIGMA` |
| `heat_linear` | `heat` | margin `m` (σ → ∞) |
| `grpo` | `grpo` | binary rubric score of the response |
| `gdpo` | `rubric_gdpo` | per-rubric GRPO normalisation, sum, batch whitening |
| `gd2po` | `rubric_gd2po` | GDPO with the GD2PO ratio-conflict filter |
| `gdpo_renorm`, `gd2po_renorm` | `rubric_*_renorm` | batch whitening replaced by group normalisation |

The GDPO and GD2PO baselines binarise the judge probability (`p > 0.5`), matching the rule-based 0/1
criteria of their official implementations; set `RUBRIC_BINARIZE=0` to feed them the soft probability.

Shared settings: train batch 32, PPO mini-batch 32, 8 rollouts per prompt, learning rate 2e-6,
3 epochs (T = 138 optimizer steps), response length 2048, bf16, no KL term, judge temperature
`JT = 8` in `p = sigmoid(m / JT)`. The reported metric is `val-core/<dataset>/reward/mean@1`, the binary
rubric score on the validation set, computed with the same judge.

### Another judge

`σ₁` is a property of the judge's margin scale. For a different judge, rescale it by the ratio of
margin scales, e.g. for GLM-4-32B:

```bash
vllm serve zai-org/GLM-4-32B-0414 --served-model-name judge --port 8013
HEAT_SIGMA1=0.1010 ARM=heat POLICY=Qwen/Qwen3-1.7B DATASET=beavertails bash scripts/train.sh
```

## Citation

```bibtex
@inproceedings{kim2027heatgrpo,
  title     = {Heat-GRPO: Heat-Kernel Group Relative Policy Optimization for Multi-Rubric Reinforcement Learning},
  author    = {Kim, Keuntae and Lee, Beomseok and Kim, Hyunwoo and Choi, Yong Suk},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=mbKUWCsPd2}
}
```

## License

MIT (see `LICENSE`). The patch in `verl_patch/` modifies verl, which is licensed under Apache-2.0.
