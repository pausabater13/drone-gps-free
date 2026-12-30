#!/usr/bin/env python3
"""depth_model.py - metric depth per camera frame with Depth Anything V2 Metric-Hypersim-Small (pretrained, no training).

Purpose : the "lidar" of the drone: one front (or belly) frame in -> depth in metres per pixel out.
Model   : Depth Anything V2 Small, metric fine-tune on Hypersim (indoor, max depth 20 m). Weights Apache-2.0 (Doc,
          model card), huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small rev 3bc65d4,
          sha256 b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545 (checked at load).
          The network (DINOv2 ViT-S/14 + DPT head) is re-written here from the published architecture; nothing
          from the download is executed (torch.load weights_only=True, strict state_dict load = every tensor
          name and shape must match).
Inputs  : BGR uint8 image (any size, drone frames 640x480); short = network input short side (multiple of 14).
Outputs : DepthModel.depth(bgr) -> float32 HxW metres (same size as the input), plus .last_ms (M per call).
Run     : python3 depth_model.py --bench [frames_dir]   (ms/frame at 3 input sizes on MPS / CPU)
          python3 depth_model.py --show img.jpg out.png  (colour depth image)
"""
import hashlib, math, os, sys, time
import numpy as np, cv2, torch
import torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "models", "depth_anything_v2_metric_small", "depth_anything_v2_metric_hypersim_vits.pth")
SHA256 = "b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545"
MAX_DEPTH_M = 20.0                       # Doc (model card: 20 for the indoor model)
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------- DINOv2 ViT-S/14 encoder ----------------
class Attn(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d); s.proj = nn.Linear(d, d)

    def forward(s, x):
        B, N, C = x.shape
        q, k, v = s.qkv(x).reshape(B, N, 3, s.h, C // s.h).permute(2, 0, 3, 1, 4)
        return s.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))


class LS(nn.Module):
    def __init__(s, d):
        super().__init__(); s.gamma = nn.Parameter(torch.ones(d))

    def forward(s, x): return x * s.gamma


class Mlp(nn.Module):
    def __init__(s, d):
        super().__init__(); s.fc1 = nn.Linear(d, 4 * d); s.fc2 = nn.Linear(4 * d, d)

    def forward(s, x): return s.fc2(F.gelu(s.fc1(x)))


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.norm1 = nn.LayerNorm(d, eps=1e-6); s.attn = Attn(d, h); s.ls1 = LS(d)
        s.norm2 = nn.LayerNorm(d, eps=1e-6); s.mlp = Mlp(d); s.ls2 = LS(d)

    def forward(s, x):
        x = x + s.ls1(s.attn(s.norm1(x)))
        return x + s.ls2(s.mlp(s.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(s, d):
        super().__init__(); s.proj = nn.Conv2d(3, d, 14, 14)

    def forward(s, x): return s.proj(x).flatten(2).transpose(1, 2)


class ViT(nn.Module):
    def __init__(s, d=384, depth=12, heads=6):
        super().__init__()
        s.cls_token = nn.Parameter(torch.zeros(1, 1, d)); s.pos_embed = nn.Parameter(torch.zeros(1, 1370, d))
        s.mask_token = nn.Parameter(torch.zeros(1, d))          # unused at inference, kept for the strict load
        s.patch_embed = PatchEmbed(d); s.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        s.norm = nn.LayerNorm(d, eps=1e-6); s._pos = {}

    def pos(s, gh, gw, dev):
        """DINOv2 interpolate_pos_encoding (bicubic, offset 0.1, no antialias), cached per grid size (CPU bicubic)."""
        key = (gh, gw, str(dev))
        if key not in s._pos:
            pe = s.pos_embed.detach().float().cpu(); M = int(math.sqrt(pe.shape[1] - 1)); d = pe.shape[2]
            p = pe[:, 1:].reshape(1, M, M, d).permute(0, 3, 1, 2)
            p = F.interpolate(p, scale_factor=((gh + 0.1) / M, (gw + 0.1) / M), mode="bicubic", antialias=False)
            assert p.shape[-2:] == (gh, gw)
            p = torch.cat([pe[:, :1], p.permute(0, 2, 3, 1).reshape(1, gh * gw, d)], 1)
            s._pos[key] = p.to(dev, s.pos_embed.dtype)
        return s._pos[key]

    def layers(s, x, idx=(2, 5, 8, 11)):
        B, _, H, W = x.shape
        t = s.patch_embed(x)
        t = torch.cat([s.cls_token.expand(B, -1, -1), t], 1) + s.pos(H // 14, W // 14, x.device)
        out = []
        for i, b in enumerate(s.blocks):
            t = b(t)
            if i in idx: out.append(s.norm(t)[:, 1:])
        return out


# ---------------- DPT head (metric: sigmoid * max depth) ----------------
class RCU(nn.Module):
    def __init__(s, f):
        super().__init__(); s.conv1 = nn.Conv2d(f, f, 3, 1, 1); s.conv2 = nn.Conv2d(f, f, 3, 1, 1)

    def forward(s, x): return s.conv2(F.relu(s.conv1(F.relu(x)))) + x


class Fusion(nn.Module):
    def __init__(s, f):
        super().__init__(); s.resConfUnit1 = RCU(f); s.resConfUnit2 = RCU(f); s.out_conv = nn.Conv2d(f, f, 1)

    def forward(s, x, skip=None, size=None):
        if skip is not None: x = x + s.resConfUnit1(skip)
        x = s.resConfUnit2(x)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=True) if size is not None else \
            F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        return s.out_conv(x)


class Scratch(nn.Module):
    def __init__(s, oc, f):
        super().__init__()
        for i, c in enumerate(oc): setattr(s, f"layer{i + 1}_rn", nn.Conv2d(c, f, 3, 1, 1, bias=False))
        for i in range(4): setattr(s, f"refinenet{i + 1}", Fusion(f))
        s.output_conv1 = nn.Conv2d(f, f // 2, 3, 1, 1)
        s.output_conv2 = nn.Sequential(nn.Conv2d(f // 2, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 1, 1), nn.Sigmoid())


class DPTHead(nn.Module):
    def __init__(s, d=384, f=64, oc=(48, 96, 192, 384)):
        super().__init__()
        s.projects = nn.ModuleList([nn.Conv2d(d, c, 1) for c in oc])
        s.resize_layers = nn.ModuleList([nn.ConvTranspose2d(oc[0], oc[0], 4, 4), nn.ConvTranspose2d(oc[1], oc[1], 2, 2),
                                         nn.Identity(), nn.Conv2d(oc[3], oc[3], 3, 2, 1)])
        s.scratch = Scratch(oc, f)

    def forward(s, feats, gh, gw):
        L = []
        for i, x in enumerate(feats):
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], gh, gw)
            L.append(s.resize_layers[i](s.projects[i](x)))
        sc = s.scratch
        r = [getattr(sc, f"layer{i + 1}_rn")(L[i]) for i in range(4)]
        p = sc.refinenet4(r[3], size=r[2].shape[2:])
        p = sc.refinenet3(p, r[2], size=r[1].shape[2:])
        p = sc.refinenet2(p, r[1], size=r[0].shape[2:])
        p = sc.refinenet1(p, r[0])
        p = F.interpolate(sc.output_conv1(p), (gh * 14, gw * 14), mode="bilinear", align_corners=True)
        return sc.output_conv2(p)


class DAV2(nn.Module):
    def __init__(s):
        super().__init__(); s.pretrained = ViT(); s.depth_head = DPTHead()

    def forward(s, x):
        gh, gw = x.shape[-2] // 14, x.shape[-1] // 14
        return s.depth_head(s.pretrained.layers(x), gh, gw)[:, 0] * MAX_DEPTH_M


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


class DepthModel:
    def __init__(s, short=266, device=None, half=True, weights=WEIGHTS):
        if _sha256(weights) != SHA256: raise RuntimeError(f"weights hash mismatch: {weights}")
        s.dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        s.net = DAV2()
        s.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        s.half = half and s.dev.type == "mps"
        s.net = s.net.to(s.dev, torch.float16 if s.half else torch.float32).eval()
        s.short = short; s.last_ms = 0.0

    def size_for(s, h, w):
        """DA-V2 'lower_bound' resize: short side = s.short, long side rounded UP to a multiple of 14."""
        k = s.short / min(h, w); up = lambda v: int(math.ceil(v * k / 14) * 14)
        return (s.short, up(w)) if h <= w else (up(h), s.short)

    @torch.no_grad()
    def depth(s, bgr, out_size=None):
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]; nh, nw = s.size_for(h, w)
        x = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_CUBIC)
        x = ((x.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        x = torch.from_numpy(np.ascontiguousarray(x)).to(s.dev, torch.float16 if s.half else torch.float32)
        d = s.net(x)
        oh, ow = out_size or (h, w)
        d = F.interpolate(d[:, None].float(), (oh, ow), mode="bilinear", align_corners=True)[0, 0]
        d = d.cpu().numpy()                       # .cpu() waits for the GPU: last_ms is the true latency
        s.last_ms = (time.perf_counter() - t0) * 1e3
        return d


def colour(d, vmax=None):
    vmax = vmax or float(np.percentile(d, 98))
    return cv2.applyColorMap(np.uint8(np.clip(d / vmax, 0, 1) * 255), cv2.COLORMAP_TURBO)


def _bench(frames_dir):
    import glob
    fs = sorted(glob.glob(os.path.join(frames_dir, "*_front.jpg")))[::50][:60] if frames_dir else []
    imgs = [cv2.imread(f) for f in fs] or [np.random.randint(0, 255, (480, 640, 3), np.uint8)] * 30
    for dev, half in (("mps", True), ("mps", False), ("cpu", False)):
        if dev == "mps" and not torch.backends.mps.is_available(): continue
        for short in (196, 266, 364, 518):
            if dev == "cpu" and short > 266: continue
            m = DepthModel(short, dev, half)
            for im in imgs[:3]: m.depth(im)                         # warm-up (kernel compile)
            ts = []
            for im in imgs[3:33]: m.depth(im); ts.append(m.last_ms)
            ts = np.array(ts)
            print(f"{dev:3s} {'fp16' if m.half else 'fp32'} input {m.size_for(480, 640)[1]}x{m.size_for(480, 640)[0]}: "
                  f"median {np.median(ts):6.1f} ms  p90 {np.percentile(ts, 90):6.1f} ms  -> {1e3 / np.median(ts):5.1f} fps "
                  f"(n={len(ts)}, M)", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--bench": _bench(a[1] if len(a) > 1 else None)
    elif a and a[0] == "--show":
        m = DepthModel(int(a[3]) if len(a) > 3 else 364); im = cv2.imread(a[1]); d = m.depth(im)
        print(f"{m.last_ms:.0f} ms, depth min/median/max {d.min():.2f}/{np.median(d):.2f}/{d.max():.2f} m")
        cv2.imwrite(a[2], np.hstack([im, colour(d)]))
    else: print(__doc__)
