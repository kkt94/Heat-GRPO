"""Heat-GRPO advantage.

For every rubric l the LLM judge returns a margin m_il = log p(YES) - log p(NO).
Instead of binarising the margin, Heat-GRPO scores a response by the probability
that each rubric is satisfied once the margin has diffused over the remaining
training horizon:

    score_i = sum_l w_l * Phi(m_il / sigma_H) / sum_l max(c_l, 0)

where c_l is the rubric weight given by the benchmark, w_l = |c_l|, and for a
negatively weighted rubric the judge probability has already been flipped by the
reward manager (see rubric_judge.util_from).

Schedules (env HEAT_SCHEDULE):
    anneal  sigma_H = sigma_1 * sqrt(H),  H = HEAT_TOTAL_STEPS - t.
            As H -> 0 the score becomes the binary rubric score 1[m > 0].
    static  sigma_H = HEAT_FIXED_SIGMA for every step.
    linear  the margin itself is used as the score (sigma -> infinity limit).

sigma_1 (env HEAT_SIGMA1, default 0.4047 nats/sqrt(step)) is the per-step diffusion of
judge margins measured on training rollouts with a Qwen3-32B judge. For another judge,
rescale it by the ratio of margin scales (e.g. 0.1010 for GLM-4-32B).

The training step t is read from env HEAT_GLOBAL_STEP, which the patched verl trainer
sets to its global step before every advantage computation, so the schedule is also
correct after resuming from a checkpoint. When the variable is absent (e.g. unit
tests) an in-process call counter is used instead.

Scores are normalised once per group (population std), and the batch is then scaled
to unit standard deviation.
"""
import collections
import math
import os

import numpy as np
import torch

SIGMA1 = float(os.environ.get("HEAT_SIGMA1", "0.4047"))
TOTAL_STEPS = int(os.environ.get("HEAT_TOTAL_STEPS", "138"))
SCHEDULE = os.environ.get("HEAT_SCHEDULE", "anneal")
FIXED_SIGMA = os.environ.get("HEAT_FIXED_SIGMA", "")
# The reward manager stores p = sigmoid(m / JT); the margin is recovered as logit(p) * JT.
JT = float(os.environ.get("RUBRIC_JUDGE_TEMP", "8.0"))

if SCHEDULE not in ("anneal", "static", "linear"):
    raise ValueError(f"HEAT_SCHEDULE must be anneal, static or linear, got {SCHEDULE!r}")
if SCHEDULE == "static" and not FIXED_SIGMA:
    raise ValueError("HEAT_SCHEDULE=static requires HEAT_FIXED_SIGMA")

_CALLS = {"n": 0}


def current_step():
    """Training step t (1-based)."""
    env = os.environ.get("HEAT_GLOBAL_STEP")
    if env is not None:
        return int(env)
    _CALLS["n"] += 1
    return _CALLS["n"]


def sigma_at(step):
    """Bandwidth sigma_H used at a given training step (None for the linear schedule)."""
    if SCHEDULE == "linear":
        return None
    if SCHEDULE == "static":
        return float(FIXED_SIGMA)
    horizon = max(TOTAL_STEPS - step, 0)
    return SIGMA1 * math.sqrt(horizon)


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / np.sqrt(2.0)))


def compute_rubric_outcome_advantage(rubric_scores, response_mask, index, mask=None, points=None, step=None):
    """Return (advantages, returns), each [batch, response_length].

    rubric_scores: [batch, M_max] judge probabilities (negative rubrics already flipped).
    mask:          [batch, M_max] 1 for real rubrics, 0 for padding.
    points:        [batch, M_max] rubric weights c_l from the benchmark.
    index:         group id (prompt uid) of every response.
    """
    rs = rubric_scores.numpy() if torch.is_tensor(rubric_scores) else np.asarray(rubric_scores)
    bs, m_max = rs.shape
    sigma_h = sigma_at(current_step() if step is None else step)

    groups = collections.defaultdict(list)
    for i, uid in enumerate(index):
        groups[uid].append(i)

    out = np.zeros(bs, dtype=np.float32)
    for idxs in groups.values():
        ii = np.asarray(idxs)
        valid = (mask[ii].min(axis=0) > 0.5) if mask is not None else np.ones(m_max, bool)
        if valid.sum() == 0:
            continue
        margin = _logit(rs[ii][:, valid]) * JT
        if points is not None:
            pts = np.asarray(points[ii[0]][valid], dtype=np.float32)
            w = np.abs(pts)
            den = max(float(np.maximum(pts, 0.0).sum()), 1e-9)
        else:
            w = np.ones(int(valid.sum()), dtype=np.float32)
            den = max(float(valid.sum()), 1e-9)

        if sigma_h is None:
            sat = margin.astype(np.float64)
        elif sigma_h > 1e-9:
            sat = _phi(margin / sigma_h)
        else:
            sat = (margin > 0).astype(np.float64)
        score = (sat @ w) / den
        sd = float(score.std())
        if sd < 1e-9:
            continue
        out[ii] = (score - score.mean()) / sd

    s = float(out.std())
    if s > 1e-8:
        out = out / s
    rm = response_mask if torch.is_tensor(response_mask) else torch.as_tensor(response_mask)
    adv = torch.as_tensor(out, dtype=torch.float32).unsqueeze(-1) * rm.float()
    return adv, adv
