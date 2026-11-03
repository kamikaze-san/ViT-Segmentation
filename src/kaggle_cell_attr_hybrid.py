# ==========================================================================
#  Severstal - ensemble kernel v2.  Paste as ONE cell.  Writes submission.csv
#
#  Same decision rule as v1 (kaggle_ensemble_cell.py): members x TTA views averaged as PROBABILITIES, then per
#  class p_c > PIX[c] at full resolution (bilinear) and the class dropped below MINA[c] pixels.  New in v2:
#    * backbones per checkpoint: "backbone_kind" = dinov3 (v1 path, identical numerics) | cradio | qwenvit
#    * both T4s: every member is replicated on each GPU and the test images are split between them in two threads
#    * per-member input normalisation (DINOv3 ImageNet, C-RADIO raw [0,1], Qwen mean/std 0.5)
#  KAGGLE_INPUT / KAGGLE_WORK / LIMIT_IMAGES env vars exist only for local testing.
# ==========================================================================
import base64, zlib
import os, glob, shutil, time, threading, numpy as np, pandas as pd, cv2, torch, torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

CKPTS     = ["model_vits_lora_r16_sub8666.pt", "model_vits_lora_r16_sub8666_pseudo01.pt"]
# E35 hybrid, NOT an average: each image is scored by ONE model. B on the 3,402 test images the pseudo student trained on
# (data/processed/pseudo_ids.csv), A on the other 2,104. The metric is a mean over pairs, so hybrid - A is B's gain on the
# images it saw and B - hybrid its gain on the images it did not.
SEEN_B64  = (
    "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"
    "+L79mK9fY7zXwyLw6P8AvgJ5uw==")
WEIGHTS   = None
TTA       = ("none", "h", "v")
PIX       = [0.60, 0.60, 0.60, 0.45]   # the ViT-S solo config, as C, D and the E22 self-trained model
MINA      = [1050, 2450, 1750, 5250]
SEEN      = {f + ".jpg" for f in zlib.decompress(base64.b64decode(SEEN_B64)).decode().split()}
assert len(SEEN) == 3402
BILINEAR  = True
HALF      = True
BS        = 4
GRID, UPS, CLASSES = (16, 100), 4, (1, 2, 3, 4)
INPUT     = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
WORK      = os.environ.get("KAGGLE_WORK", "/kaggle/working")
LIMIT     = int(os.environ.get("LIMIT_IMAGES", "0"))       # 0 = all test images


class HeadNet(nn.Module):
    def __init__(self, dim, hidden, n_classes=5, upscale=4):
        super().__init__()
        self.trunk = nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.GELU(),
                                   nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU())
        self.out = nn.Conv2d(hidden, n_classes * upscale * upscale, 1)
        self.shuffle = nn.PixelShuffle(upscale)

    def forward(self, x):
        return self.shuffle(self.out(self.trunk(x)))


class ProgressiveHead(nn.Module):
    def __init__(self, dim, hidden, n_classes=5):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.GELU(),
                                  nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU())
        h2 = hidden // 2
        self.to8 = nn.Conv2d(hidden, h2 * 4, 1)
        self.at8 = nn.Sequential(nn.Conv2d(h2, h2, 3, padding=1), nn.GELU())
        h4 = h2 // 2
        self.to4 = nn.Conv2d(h2, h4 * 4, 1)
        self.at4 = nn.Sequential(nn.Conv2d(h4, h4, 3, padding=1), nn.GELU())
        self.out = nn.Conv2d(h4, n_classes, 1)
        self.up = nn.PixelShuffle(2)

    def forward(self, x):
        x = self.stem(x)
        x = self.at8(self.up(self.to8(x)))
        x = self.at4(self.up(self.to4(x)))
        return self.out(x)


class SimplexHead(nn.Module):
    def __init__(self, dim, hidden, n_classes=5, upscale=4, etf_dim=16):
        super().__init__()
        self.trunk = nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.GELU(),
                                   nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU())
        self.out = nn.Conv2d(hidden, etf_dim * upscale * upscale, 1)
        self.shuffle = nn.PixelShuffle(upscale)
        self.register_buffer("etf", torch.zeros(etf_dim, n_classes))
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        z = F.normalize(self.shuffle(self.out(self.trunk(x))).float(), dim=1)
        return self.log_scale.float().exp().clamp(1.0, 50.0) * torch.einsum("bdhw,dk->bkhw", z, self.etf.float())


def rle_encode(mask):
    p = np.concatenate([[0], mask.flatten(order="F"), [0]])
    r = np.where(p[1:] != p[:-1])[0] + 1
    r[1::2] -= r[::2]
    return " ".join(str(x) for x in r)


assert torch.cuda.is_available(), "Settings > Accelerator > GPU T4 x2"
DEVICES = (os.environ["DEVICES_OVERRIDE"].split(",") if os.environ.get("DEVICES_OVERRIDE")   # local test only
           else [f"cuda:{i}" for i in range(torch.cuda.device_count())])
t0 = time.time()


def find_one(pattern, root=INPUT):
    hits = glob.glob(f"{root}/**/{pattern}", recursive=True)
    assert hits, f"NOT FOUND: {pattern} - dataset not attached, or wrong version"
    return hits[0]


CKPT_PATHS = [find_one(n) for n in CKPTS]
SUB_CSV = find_one("sample_submission.csv")
IMG_DIR = find_one("test_images")
DEFAULT_MID = "facebook/dinov3-vits16-pretrain-lvd1689m"
IMAGENET = (np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32))


def cfg_dir_for(model_id, ckpt_path):
    """v1's DINOv3 config resolution, unchanged (config_<short>.json, else beside the checkpoint, else ViT-S)."""
    short = model_id.split("dinov3-")[-1].split("-")[0]
    hits = glob.glob(f"{INPUT}/**/config_{short}.json", recursive=True)
    if hits:
        d = f"{WORK}/cfg_{short}"
        os.makedirs(d, exist_ok=True)
        shutil.copy(hits[0], f"{d}/config.json")
        return d
    own = os.path.dirname(ckpt_path)
    if os.path.exists(f"{own}/config.json"):
        return own
    assert short == "vits16", f"{os.path.basename(ckpt_path)} needs config_{short}.json in {INPUT}"
    return os.path.dirname(find_one("config.json"))


def remap(sd, want):
    if set(sd) == want:
        return sd
    stripped = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
    if set(stripped) == want:
        return stripped
    prefixed = {("model." + k): v for k, v in sd.items()}
    assert set(prefixed) == want, "checkpoint keys match neither layout"
    return prefixed


def adapter_dir(name, with_code):
    """Rebuild a model directory from the flattened dataset: config_<name>.json (+ C-RADIO's .py files)."""
    d = f"{WORK}/bb_{name}"
    os.makedirs(d, exist_ok=True)
    shutil.copy(find_one(f"config_{name}.json"), f"{d}/config.json")
    if with_code:
        src = os.path.dirname(find_one("radio_model.py"))
        for f in glob.glob(f"{src}/*.py"):
            shutil.copy(f, d)
    return d


class Member:
    """One checkpoint on one device: feats(x01) -> (B, 4*dim, 16, 100), from RGB in [0, 1]."""

    def __init__(self, ck, path, device):
        self.device, self.kind = device, ck.get("backbone_kind") or "dinov3"
        taps = tuple(ck["tap_layers"])
        if self.kind == "dinov3":
            mid = ck.get("model_id") or DEFAULT_MID
            cfg = AutoConfig.from_pretrained(cfg_dir_for(mid, path))
            self.bb = AutoModel.from_config(cfg)
            self.bb.load_state_dict(remap(ck["backbone"], set(self.bb.state_dict())), strict=True)
            dim, self.ns, self.norm, self.name = cfg.hidden_size, 1 + getattr(cfg, "num_register_tokens", 0), IMAGENET, mid.split("/")[-1]
        elif self.kind == "cradio":
            d = adapter_dir(ck["backbone_name"], with_code=True)
            cfg = AutoConfig.from_pretrained(d, trust_remote_code=True)
            self.bb = AutoModel.from_config(cfg, trust_remote_code=True)
            self.bb.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["backbone"].items()}, strict=True)
            dim, self.norm, self.name = int(self.bb.radio_model.model.embed_dim), (np.zeros(3, np.float32), np.ones(3, np.float32)), ck["backbone_name"]
        elif self.kind == "qwenvit":
            from transformers import Qwen3VLVisionModel
            vc = AutoConfig.from_pretrained(adapter_dir(ck["backbone_name"], with_code=False)).vision_config
            self.bb = Qwen3VLVisionModel(vc)
            self.bb.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["backbone"].items()}, strict=True)
            dim, self.norm, self.name = int(vc.hidden_size), (np.full(3, 0.5, np.float32), np.full(3, 0.5, np.float32)), ck["backbone_name"]
            self.ps, self.tps, self.m = int(vc.patch_size), int(vc.temporal_patch_size), int(vc.spatial_merge_size)
            self.cap = {}
            for idx, mg in zip(self.bb.deepstack_visual_indexes, self.bb.deepstack_merger_list):
                mg.register_forward_pre_hook(lambda _m, inp, i=int(idx): self.cap.__setitem__(i, inp[0]))
            self.bb.merger.register_forward_pre_hook(lambda _m, inp: self.cap.__setitem__(len(self.bb.blocks) - 1, inp[0]))
        else:
            raise ValueError(self.kind)
        self.taps = taps
        arch = ck.get("head_arch", "conv")
        self.hd = (SimplexHead(dim * len(taps), ck["hidden"]) if arch == "simplex"
                   else ProgressiveHead(dim * len(taps), ck["hidden"]) if arch == "progressive"
                   else HeadNet(dim * len(taps), ck["hidden"]))
        self.hd.load_state_dict(ck["head"])
        self.dec = "sigmoid" if ck.get("loss") == "bce_dice" else "softmax"
        self.bb, self.hd = self.bb.to(device).eval(), self.hd.to(device).eval()
        self.mean = torch.tensor(self.norm[0], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.norm[1], device=device).view(1, 3, 1, 1)
        self.info = f"{self.kind}:{self.name} taps {taps} head {arch} decision {self.dec} val {ck.get('val_mean_dice', float('nan')):.4f}"

    def feats(self, x01):
        x = (x01 - self.mean) / self.std
        if self.kind == "dinov3":
            o = self.bb(pixel_values=x, output_hidden_states=True)
            tok = torch.cat([F.layer_norm(o.hidden_states[t + 1][:, self.ns:, :], (o.hidden_states[t + 1].shape[-1],))
                             for t in self.taps], -1)
            return tok.permute(0, 2, 1).reshape(len(x), -1, *GRID)
        if self.kind == "cradio":
            outs = self.bb.radio_model.forward_intermediates(x, indices=list(self.taps), output_fmt="NLC", intermediates_only=True)
            tok = torch.cat([F.layer_norm(o, (o.shape[-1],)) for o in outs], -1)
            return tok.permute(0, 2, 1).reshape(len(x), -1, *GRID)
        B, C, H, W = x.shape                                   # qwenvit: Qwen's patchify, then undo merge-window order
        ps, tps, m = self.ps, self.tps, self.m
        gh, gw = H // ps, W // ps
        t = x.unsqueeze(1).expand(B, tps, C, H, W).reshape(B, 1, tps, C, gh // m, m, ps, gw // m, m, ps)
        pv = t.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).reshape(B * gh * gw, C * tps * ps * ps)
        self.cap.clear()
        self.bb(pv, grid_thw=torch.tensor([[1, gh, gw]] * B, device=x.device))
        out = []
        for i in self.taps:
            h = self.cap[i].reshape(B, gh // m, gw // m, m, m, -1).permute(0, 1, 3, 2, 4, 5).reshape(B, gh * gw, -1)
            out.append(F.layer_norm(h, (h.shape[-1],)))
        return torch.cat(out, -1).permute(0, 2, 1).reshape(B, -1, gh, gw)


replicas = [[] for _ in DEVICES]          # one member list PER WORKER (not per device name: names may repeat)
for path in CKPT_PATHS:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for w_i, d in enumerate(DEVICES):
        replicas[w_i].append(Member(ck, path, d))
    print(f"loaded {os.path.basename(path)} | {replicas[0][-1].info} | on {len(DEVICES)} worker(s)")
    del ck

sub = pd.read_csv(SUB_CSV)
columns = list(sub.columns)
wide = "ImageId_ClassId" in columns
key = "ImageId_ClassId" if wide else "ImageId"
image_ids = sorted({s.rsplit("_", 1)[0] if wide else s for s in sub[key].astype(str)})
if LIMIT:
    image_ids = image_ids[:LIMIT]
print(f"columns {columns} | {len(image_ids)} images -> {len(image_ids)*4} rows | devices {DEVICES}")

W = [1.0] * len(CKPT_PATHS) if WEIGHTS is None else [float(w) for w in WEIGHTS]
assert len(W) == len(CKPT_PATHS) and all(len(r) == len(W) for r in replicas), "members and weights out of step"


@torch.no_grad()
def probs(x01, members):
    acc, tot = 0.0, 0.0
    for mb, w in zip(members, W):
        for v in TTA:
            xv = x01 if v == "none" else torch.flip(x01, [3] if v == "h" else [2])
            lg = mb.hd(mb.feats(xv)).float()
            if mb.dec == "sigmoid":
                p = torch.sigmoid(lg)
                p[:, 0] = 0.0
            else:
                p = lg.softmax(1)
            if v != "none":
                p = torch.flip(p, [3] if v == "h" else [2])
            acc = acc + w * p
            tot += w
    return acc / tot


results, kept_total, done = {}, [0], [0]
lock = threading.Lock()


def worker(w_i, dev, ids):
    members = replicas[w_i]
    torch.cuda.set_device(dev)
    groups = [[f for f in ids if f not in SEEN], [f for f in ids if f in SEEN]]      # same order as CKPTS: A, B
    batches = [(members[m_i], g[i0:i0 + BS]) for m_i, g in enumerate(groups) for i0 in range(0, len(g), BS)]
    for mb, ch in batches:
        x = np.stack([(cv2.imread(f"{IMG_DIR}/{f}")[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1) for f in ch])
        x = torch.from_numpy(x).to(dev)
        with (torch.autocast("cuda", dtype=torch.float16) if HALF else torch.autocast("cuda", enabled=False)):
            p = probs(x, [mb])
        p = p.cpu().numpy()
        for k, image_id in enumerate(ch):
            out = []
            for j, c in enumerate(CLASSES):
                if BILINEAR:
                    full = cv2.resize(p[k, c], (1600, 256), interpolation=cv2.INTER_LINEAR) > PIX[j]
                    area = full.sum()
                else:
                    small = p[k, c] > PIX[j]
                    area = small.sum() * (UPS * UPS)
                if area < MINA[j]:
                    rle = ""
                else:
                    full = full if BILINEAR else np.repeat(np.repeat(small, UPS, 0), UPS, 1)
                    rle = rle_encode(full.astype(np.uint8))
                out.append((c, rle))
            with lock:
                results[image_id] = out
                kept_total[0] += sum(1 for _, r in out if r)
        with lock:
            done[0] += len(ch)
            n = done[0]
        if n % 500 < BS:
            el = time.time() - t0
            print(f"  {n}/{len(image_ids)}  {el:.0f}s, ~{el / n * len(image_ids):.0f}s projected", flush=True)


chunks = [image_ids[i::len(DEVICES)] for i in range(len(DEVICES))]
threads = [threading.Thread(target=worker, args=(i, d, ids)) for i, (d, ids) in enumerate(zip(DEVICES, chunks))]
for th in threads:
    th.start()
for th in threads:
    th.join()
assert len(results) == len(image_ids), f"only {len(results)} of {len(image_ids)} images processed"

rows = []
for image_id in image_ids:                                    # same row order as v1
    for c, rle in results[image_id]:
        rows.append({"ImageId_ClassId": f"{image_id}_{c}", "EncodedPixels": rle} if wide
                    else {"ImageId": image_id, "EncodedPixels": rle, "ClassId": c})
df = pd.DataFrame(rows)[columns]
df.to_csv(os.path.join(WORK, "submission.csv") if WORK != "/kaggle/working" else "submission.csv", index=False)
n_pairs = len(image_ids) * 4
print(f"\nwrote submission.csv: {len(df)} rows, {kept_total[0]} non-empty = {100*kept_total[0]/n_pairs:.2f}% predicted-positive rate")
print(f"hybrid: {sum(f in SEEN for f in image_ids)} images from B, {sum(f not in SEEN for f in image_ids)} from A")
print(f"total {time.time()-t0:.0f}s on {len(DEVICES)} GPU(s)")
