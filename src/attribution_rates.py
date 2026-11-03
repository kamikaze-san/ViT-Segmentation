"""E35 follow-up: do the ViT-S solos differ in how much they fire? They were scored at one fixed rule, not rate-matched,
so a firing-rate shift could pass for a better model. Runs the real Kaggle cell on all 5,506 test images locally and
compares the submissions, overall and split into the 3,402 images the pseudo students trained on and the other 2,104.
  python attribution_rates.py run <A|B|Cp|C|D|self|hybrid|selfm>     # one at a time; writes kaggle_local_test/work_rate_<tag>/
  python attribution_rates.py match                            # PIX for the self-labelled model at C's firing rates; writes its cell
  python attribution_rates.py report                           # writes outputs/ensemble_maps/attr_rates.json
"""
import json, os, re, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from train_lora import DATA_DIR

T = os.path.join(ROOT, "outputs", "kaggle_local_test")
MODELS = {"A": "model_vits_lora_r16_sub8666.pt", "B": "model_vits_lora_r16_sub8666_pseudo01.pt",
          "Cp": "model_vits_lora_r16_seed1.pt", "C": "model_vits_lora_r16.pt",
          "D": "model_vits_lora_r16_pseudo01.pt", "self": "model_vits_lora_r16_self01.pt"}
PIX, MINA = [0.60, 0.60, 0.60, 0.45], [1050, 2450, 1750, 5250]
EDGES = np.round(np.arange(0.0, 1.0001, 0.01), 2)
CELLS = {"hybrid": "hybrid", "selfm": "self_matched"}


def areas_ge(p_full):
    counts, _ = np.histogram(p_full, bins=EDGES)
    return np.cumsum(counts[::-1])[::-1]                   # pixels with prob >= EDGES[k]


def work(tag):
    return os.path.join(T, f"work_rate_{tag}").replace("\\", "/")


def run(tag, areas=None):
    src = open(os.path.join(ROOT, "src", f"kaggle_cell_attr_{CELLS.get(tag, 'seed1_solo')}.py"), encoding="utf-8").read()
    if tag in MODELS:
        src, n = re.subn(r"^CKPTS\s*=.*$", f'CKPTS = ["{MODELS[tag]}"]', src, flags=re.M)
        assert n == 1
    for var, pat, full in (("SUB_CSV", "sample_submission.csv", "sample_submission.csv"), ("IMG_DIR", "test_images", "test_images")):
        old = f'{var} = find_one("{pat}")'
        assert src.count(old) == 1, old
        src = src.replace(old, f"{var} = {os.path.join(DATA_DIR, full)!r}")
    os.makedirs(work(tag), exist_ok=True)
    os.environ.update({"KAGGLE_INPUT": os.path.join(T, "input").replace("\\", "/"), "KAGGLE_WORK": work(tag),
                       "DEVICES_OVERRIDE": "cuda:0"})
    os.chdir(work(tag))
    g = {"__name__": "__main__"}
    if areas is not None:                                  # also record per image and class the area at every threshold
        old = "        p = p.cpu().numpy()\n"
        assert src.count(old) == 1
        src = src.replace(old, old + "        for k, f in enumerate(ch):\n"
                          "            AREAS[f] = np.stack([AREAS_GE(cv2.resize(p[k, c], (1600, 256), interpolation=cv2.INTER_LINEAR)) for c in CLASSES])\n")
        g.update(AREAS=areas, AREAS_GE=areas_ge)
    exec(compile(src, f"cell_{tag}", "exec"), g)


def match():
    areas = {}
    run("self", areas)
    A = np.stack([areas[f] for f in sorted(areas)])        # images x 4 classes x 100 thresholds
    rate = lambda j, k: float((A[:, j, k] >= MINA[j]).mean())
    c = load("C")
    tgt = [float((c[c.ClassId == cl].area > 0).mean()) for cl in (1, 2, 3, 4)]
    best = [min(range(100), key=lambda k: abs(rate(j, k) - tgt[j])) for j in range(4)]
    pix = [float(EDGES[k]) for k in best]
    res = {"model": MODELS["self"], "target": "C (vits_lora_r16) at the solo rule", "min_area": MINA,
           "target_rate_pct": [round(100 * v, 3) for v in tgt],
           "self_at_solo_pix_pct": [round(100 * rate(j, int(round(PIX[j] * 100))), 3) for j in range(4)],
           "matched_pix": pix, "matched_rate_pct": [round(100 * rate(j, best[j]), 3) for j in range(4)]}
    json.dump(res, open(os.path.join(ROOT, "outputs", "ensemble_maps", "attr_self_match.json"), "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    src = open(os.path.join(ROOT, "src", "kaggle_cell_attr_seed1_solo.py"), encoding="utf-8").read()
    ck_line = 'CKPTS     = ["' + MODELS["self"] + '"]          # E35: the E22 self-labelled ViT-S, at the firing rates of C'
    src, n1 = re.subn(r"^CKPTS\s*=.*$", ck_line, src, flags=re.M)
    src, n2 = re.subn(r"^PIX\s*=.*$", f"PIX       = {pix}   # rate-matched to C at the ViT-S solo rule (attribution_rates.py match)", src, flags=re.M)
    assert n1 == 1 and n2 == 1
    open(os.path.join(ROOT, "src", "kaggle_cell_attr_self_matched.py"), "w", encoding="utf-8", newline="\n").write(src)


def load(tag):
    df = pd.read_csv(os.path.join(work(tag), "submission.csv")).fillna("")
    df["area"] = [sum(int(x) for x in r.split()[1::2]) for r in df.EncodedPixels]
    return df


def stats(df):
    out = {"pct_images_firing_c1_c4": [], "mean_mask_area_c1_c4": []}
    for c in (1, 2, 3, 4):
        d = df[df.ClassId == c]
        fired = d[d.area > 0]
        out["pct_images_firing_c1_c4"].append(round(100 * len(fired) / len(d), 3))
        out["mean_mask_area_c1_c4"].append(round(float(fired.area.mean()), 0) if len(fired) else 0.0)
    out["predicted_positive_pct"] = round(100 * float((df.area > 0).mean()), 3)
    return out


def report():
    seen = set(pd.read_csv(os.path.join(ROOT, "data", "processed", "pseudo_ids.csv")).ImageId)
    dfs = {t: load(t) for t in (*MODELS, "selfm") if os.path.exists(os.path.join(work(t), "submission.csv"))}
    res = {"images": {"all": 5506, "seen_by_pseudo_students": len(seen), "unseen": 5506 - len(seen)}, "models": {}, "pairs_pct_differing": {}}
    for t, df in dfs.items():
        s = df.ImageId.isin(seen)
        res["models"][t] = {"all": stats(df), "seen": stats(df[s]), "unseen": stats(df[~s])}
        print(f"{t:>5} all {res['models'][t]['all']['predicted_positive_pct']:7.3f}% {res['models'][t]['all']['pct_images_firing_c1_c4']}"
              f" | seen {res['models'][t]['seen']['pct_images_firing_c1_c4']} | unseen {res['models'][t]['unseen']['pct_images_firing_c1_c4']}"
              f" | area {res['models'][t]['all']['mean_mask_area_c1_c4']}")
    for a, b in (("A", "B"), ("C", "D"), ("C", "Cp"), ("A", "C"), ("B", "D"), ("C", "self")):
        res["pairs_pct_differing"][f"{a}~{b}"] = round(100 * float(((dfs[a].area > 0).values != (dfs[b].area > 0).values).mean()), 3)
    print(res["pairs_pct_differing"])
    if os.path.exists(os.path.join(work("hybrid"), "submission.csv")):
        h, s = load("hybrid"), dfs["A"].ImageId.isin(seen).values
        assert (h.ImageId.values == dfs["A"].ImageId.values).all() and (h.ClassId.values == dfs["A"].ClassId.values).all()
        want = np.where(s, dfs["B"].EncodedPixels.values, dfs["A"].EncodedPixels.values)
        dec = ((h.area.values > 0) == (want != "")).sum()
        res["hybrid_vs_merged_solos"] = {"rows": len(h), "same_decision": int(dec), "identical_rle": int((h.EncodedPixels.values == want).sum())}
        print("hybrid vs merged A/B solos:", res["hybrid_vs_merged_solos"])
    json.dump(res, open(os.path.join(ROOT, "outputs", "ensemble_maps", "attr_rates.json"), "w"), indent=1)


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "run" else match() if sys.argv[1] == "match" else report()
