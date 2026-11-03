"""E35: a stratified random subset of train12k for the pseudo-label attribution 2x2.

8,666 = 12,068 - 3,402, so "8,666 real + the 3,402 round-1 pseudo labels" has exactly train12k's count. Images are
stratified by their defect-class signature (which of classes 1-4 they contain, from train.csv; 'none' if clean), so the
subset keeps train12k's class mix; within each stratum the pick is random with a fixed seed.
  python make_subset_split.py [--n 8666] [--seed 0] [--out train8666]
"""
import argparse, os
import numpy as np, pandas as pd

from train_lora import DATA_DIR

HERE = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(HERE, "..", "data", "processed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8666)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="train8666")
    a = ap.parse_args()
    out = os.path.join(PROC, f"{a.out}_ids.csv")
    assert not os.path.exists(out), f"{out} exists - refusing to overwrite a split other runs may depend on"
    ids = pd.read_csv(os.path.join(PROC, "train12k_ids.csv"))["ImageId"].tolist()
    lab = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    sig = lab.groupby("ImageId")["ClassId"].apply(lambda c: "".join(str(x) for x in sorted(set(c))))
    s = pd.Series({i: sig.get(i, "none") for i in ids})
    rng = np.random.default_rng(a.seed)
    frac = a.n / len(ids)
    quota = {g: int(np.floor(len(m) * frac)) for g, m in s.groupby(s).groups.items()}
    short = a.n - sum(quota.values())                     # largest remainders get the leftover picks
    rem = sorted(s.groupby(s).groups, key=lambda g: len(s[s == g]) * frac - quota[g], reverse=True)
    for g in rem[:short]:
        quota[g] += 1
    pick = []
    for g, q in quota.items():
        members = sorted(s[s == g].index)
        pick += list(rng.choice(members, size=q, replace=False))
    pick = sorted(pick)
    assert len(pick) == a.n and len(set(pick)) == a.n and set(pick) <= set(ids)
    pd.DataFrame({"ImageId": pick}).to_csv(out, index=False)
    sub = s[pick]
    print(f"wrote {out}: {len(pick)} of {len(ids)} train12k images (seed {a.seed})")
    for g in sorted(quota, key=lambda g: -len(s[s == g])):
        print(f"  {g:>5}: train12k {int((s == g).sum()):5d} ({100 * (s == g).mean():5.2f}%) | subset {int((sub == g).sum()):5d} ({100 * (sub == g).mean():5.2f}%)")


if __name__ == "__main__":
    main()
