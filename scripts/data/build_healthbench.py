#!/usr/bin/env python3
"""HealthBench -> verl parquet.

Train: HealthBench (OSS eval) prompts not in HealthBench Hard, 6 <= #rubrics <= 16, <= 6 turns,
       shuffled with random.Random(1234), first 1,500.
Val:   HealthBench Hard with the same filter, shuffled with random.Random(77), first 611.

Usage: python build_healthbench.py OUT_DIR
"""
import json
import os
import random
import sys
import urllib.request

import pandas as pd

BASE = "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/"
FILES = {"all": "2025-05-07-06-14-12_oss_eval.jsonl", "hard": "hard_2025-05-08-21-00-10.jsonl"}
N_TRAIN, N_VAL = 1500, 611


def load(name):
    with urllib.request.urlopen(BASE + FILES[name], timeout=120) as r:
        return [json.loads(x) for x in r.read().decode("utf-8").splitlines() if x.strip()]


def keep(x):
    return 6 <= len(x["rubrics"]) <= 16 and len(x["prompt"]) <= 6


def conv_text(prompt):
    return "\n".join(f"{m['role']}: {m['content']}" for m in prompt)


def rows(src, split):
    out = []
    for i, x in enumerate(src):
        out.append(
            {
                "data_source": "healthbench",
                "prompt": [{"role": m["role"], "content": m["content"]} for m in x["prompt"]],
                "ability": "medical",
                "reward_model": {"style": "model", "ground_truth": ""},
                "extra_info": {
                    "split": split,
                    "index": i,
                    "prompt_id": x.get("prompt_id", ""),
                    "conv_text": conv_text(x["prompt"]),
                    "rubrics": [{"criterion": r["criterion"], "points": float(r["points"])} for r in x["rubrics"]],
                },
            }
        )
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    os.makedirs(out_dir, exist_ok=True)
    hard, full = load("hard"), load("all")
    hard_ids = {x.get("prompt_id", "") for x in hard}

    train = [x for x in full if x.get("prompt_id", "") not in hard_ids and keep(x)]
    random.Random(1234).shuffle(train)
    val = [x for x in hard if keep(x)]
    random.Random(77).shuffle(val)

    for name, src in (("train", train[:N_TRAIN]), ("val", val[:N_VAL])):
        path = os.path.join(out_dir, f"healthbench_{name}.parquet")
        pd.DataFrame(rows(src, name)).to_parquet(path, index=False)
        print(f"wrote {path} ({len(src)} rows)")


if __name__ == "__main__":
    main()
