#!/usr/bin/env python3
"""RaR-Science / RaR-Medicine -> verl parquet.

Rubric weights come from the grade prefix of each rubric in `rubric_list`:
Essential, Important and Optional -> +1, Pitfall -> -1 (no prefix -> +1).
Rows without rubrics are dropped. The official train and test splits are then subsampled to the
size of the HealthBench setup with numpy.random.default_rng(0): 1,500 train and 611 validation prompts.

Usage: python build_rar.py OUT_DIR
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from datasets import load_dataset

DATASETS = {"science": "anisha2102/RaR-Science", "medicine": "anisha2102/RaR-Medicine"}
GRADE = {"essential": 1, "important": 1, "optional": 1, "pitfall": -1}
N_TRAIN, N_VAL = 1500, 611


def points_of(criterion):
    m = re.match(r"\s*([A-Za-z]+)\s+Criteria\s*:", criterion)
    return GRADE.get(m.group(1).lower(), 1) if m else 1


def convert(domain, split):
    ds = load_dataset(DATASETS[domain], split=split)
    rows = []
    for r in ds:
        rubric_list = r.get("rubric_list") or []
        if isinstance(rubric_list, str):
            rubric_list = json.loads(rubric_list)
        if not rubric_list:
            continue
        rubrics = [{"criterion": c, "points": points_of(c)} for c in rubric_list]
        prompt = [{"role": "user", "content": r["question"]}]
        rows.append(
            {
                "data_source": f"rar_{domain}",
                "prompt": prompt,
                "ability": domain,
                "reward_model": {"ground_truth": json.dumps(rubrics, ensure_ascii=False), "style": "rule"},
                "extra_info": {
                    "conv_text": f"user: {r['question']}",
                    "index": len(rows),
                    "prompt_id": f"{domain.capitalize()}_{split}_{len(rows)}",
                    "rubrics": rubrics,
                    "split": split,
                },
            }
        )
    return pd.DataFrame(rows)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    os.makedirs(out_dir, exist_ok=True)
    for domain in ("medicine", "science"):
        train, test = convert(domain, "train"), convert(domain, "test")
        rng = np.random.default_rng(0)
        train = train.iloc[sorted(rng.choice(len(train), N_TRAIN, replace=False))].reset_index(drop=True)
        test = test.iloc[sorted(rng.choice(len(test), N_VAL, replace=False))].reset_index(drop=True)
        for name, df in (("train", train), ("val", test)):
            path = os.path.join(out_dir, f"rar_{domain}_{name}.parquet")
            df.to_parquet(path)
            print(f"wrote {path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
