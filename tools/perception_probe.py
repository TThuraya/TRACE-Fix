#!/usr/bin/env python3
"""Perception check: is the target decodable from the frozen visual tokens that the model's language model receives?

Uses the vision-tower taps of `backbones/vision_features.py` on each model's language-model token grid (Qwen2.5-VL
30 x 30 merged tokens, MedGemma 16 x 16; seeded projection to 256 dims) and the logistic-regression probe of
`backbones/linear_probe.py` (`Probe`). The label of a token is the number of the organ's pixels in its grid cell
(`cell_counts`).

The read is taken on the tokens the LANGUAGE MODEL RECEIVES ("merged": Qwen2.5-VL's merger output, MedGemma's
multimodal-projector output), added here to the taps of `vision_features`. The planted perception fault (F2) edits
exactly those tokens, so a read at an earlier ViT block could not see it. ViT blocks (mid, last) are kept as secondary
measures of where target information is lost.

Each model is read at the resolution ITS OWN pipeline gives its language model: VisionReasoner and MedReasoner squash
the slice to 840 x 840 (30 x 30 tokens), MedGemma's processor to 896 x 896 (16 x 16); LENS resizes with
qwen_vl_utils.smart_resize (factor 28, at most 1e6 pixels; as `lens_model.preprocess`), which keeps these small CT
slices near their native size: (h/28) x (w/28) tokens, e.g. 6 x 9. A read of LENS at 840 x 840 would use a
representation its pipeline never produces. Grids may be rectangular.

Probes are per ORGAN and side-agnostic (left and right kidney are one class): perception asks whether the structure
is visible in the features; which side it is on is a question for reasoning and localisation. For the same reason a
case's read score excludes the twin's tokens from the negatives. Candidate read rules (`rules`), all recorded:
pointing (the top-scoring token lies on the target), top-3 (one of the three top-scoring tokens does; the rule of the
perception check) and the AUROC rule (the case's AUROC is at least the organ's 5th percentile over held-out probe
slices).

  cohort          the probe cohort, from the design split only (no scan of the validation or test split): per target,
                  P scans that pass the cohort quality filters (`totalseg_cohort.quality`), with their largest- and
                  median-area slices; a fifth of the scans is held out (fold `val`)
                  -> cohorts/totalseg_probe_devb.json
  cache           render every probe and survey slice once (image + label slice) -> features/cache/ (not versioned);
                  extract reads it, so the volumes are not reloaded per model
  extract M       features of the probe cohort and of the survey slices (`totalseg_dev`, validation split) at the
                  merged tokens and `BLOCKS[M]`, in the default rendering (`c1+native`: the three-window composite at
                  native size)
                  -> features/<M>/{probe,survey}_{merged,b<block>}.npz   (not versioned)
  read M          fit one probe per organ and feature set on the train fold (80 % of the probe scans) and report
                  held-out token AUROC on the val fold; then score every survey case on the MERGED tokens: AUROC of the
                  target's tokens against all tokens off the target and off its twin, pointing and every other rule
                  -> results/survey/perception_<M>_totalseg_dev.json; probe weights -> features/<M>/probes.npz
  extract-hosts M merged-token features of the planted-fault hosts (cohorts/totalseg_hosts.json)
                  -> features/<M>/hosts_merged.npz
  read-hosts M    every read rule, with the probes of `read`, on the untouched tokens and under F2 (target cells
                  overwritten with the mean of non-target body cells, the same edit `tracefix.faults` plants)
                  -> results/planted/perception_<M>.json
  extract-b M     merged-token features of cohort B (`totalseg_b`) in the model's presentation (`TS.PRESENTATION`);
                  the probe cohort is extracted again in that presentation when it is not c1+native (LENS,
                  MedReasoner); existing files are skipped -> features/<M>/{surveyB,probeB}_merged.npz
  read-b M        probes refitted on the train fold in the model's presentation; every rule on cohort B
                  -> results/survey/perception_<M>_totalseg_b.json
  extract-c1 M    as extract-b, on the slices of an evaluation cohort (--cohort, default `totalseg_c1_devb`)
                  -> features/<M>/surveyC1_merged.npz (another cohort C: survey_<C>_merged.npz)
  read-c1 M       as read-b on that cohort; the probes are always fitted on the design-split probe cohort
                  -> results/survey/perception_<M>_<C>.json, the perception read of the stage walk (`stage_refresh`)
Usage: perception_probe.py cohort [--p 20] | cache | extract <model> | read <model>
       | extract-hosts <model> | read-hosts <model> | extract-b <model> | read-b <model>
       | extract-c1 <model> [--cohort C] | read-c1 <model> [--cohort C]
"""
import argparse, collections, hashlib, json, pathlib, sys, time
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
P2T = P3 / "backbones"
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from totalseg_cohort import quality, SEED

ORGANS = {"liver": ["liver"], "spleen": ["spleen"], "stomach": ["stomach"], "urinary_bladder": ["urinary_bladder"],
          "kidney": ["kidney_left", "kidney_right"], "adrenal_gland": ["adrenal_gland_left", "adrenal_gland_right"],
          "lung_upper_lobe": ["lung_upper_lobe_left", "lung_upper_lobe_right"], "pancreas": ["pancreas"],
          "gallbladder": ["gallbladder"], "thyroid_gland": ["thyroid_gland"],
          "kidney_cyst": ["kidney_cyst_left", "kidney_cyst_right"]}
ORGAN_OF = {t: o for o, ts in ORGANS.items() for t in ts}
BLOCKS = {"vr": [15, 31], "medreasoner": [15, 31], "lens": [15, 31], "medgemma": [13, 26]}   # mid and last ViT block
READ = "merged"
NAMES = {"vr": "VisionReasoner-7B", "medreasoner": "MedReasoner-7B", "lens": "LENS-3B", "medgemma": "MedGemma-4B"}
PROBE_COH = P3 / "cohorts/totalseg_probe_devb.json"


def cohort(p):
    dev = json.loads((P3 / "cohorts/totalseg_dev.json").read_text())
    idx = json.loads((P3 / "data/totalseg_dev_index.json").read_text())
    dev_b, rng = dev["dev_b"], np.random.default_rng(SEED + 2)
    slices, rejected = {}, 0
    for t in TS.TARGETS:
        pool, n = [s for s in dev_b if idx[s][t]], 0
        for sid in rng.permutation(pool):
            if quality(str(sid), t, idx[sid][t][0][1]):
                rejected += 1
                continue
            for cat, z, _ in idx[sid][t]:
                slices.setdefault((str(sid), int(z)), t)
            n += 1
            if n == p:
                break
    sids = sorted({s for s, _ in slices})
    val = set(np.random.default_rng(SEED + 3).choice(sids, len(sids) // 5, replace=False).tolist())
    rows = [{"key": f"{s}_z{z:03d}", "case_id": s, "z": z, "drawn_for": t, "fold": "val" if s in val else "train"}
            for (s, z), t in sorted(slices.items())]
    PROBE_COH.write_text(json.dumps({"seed": SEED + 2, "p": p, "split": "dev_b", "rejected": rejected, "slices": rows}, indent=1))
    print(f"{len(rows)} slices from {len(sids)} dev_b scans ({len(val)} scans held out for block choice); "
          f"rejected {rejected}; sha256 {hashlib.sha256(PROBE_COH.read_bytes()).hexdigest()}")


CACHE = P3 / "features/cache"


def rendered(sid, z):
    """(rgb, display label slice), cached; the image does not depend on the target."""
    f = CACHE / f"{sid}_z{z:03d}.npz"
    if f.exists():
        d = np.load(f)
        return d["rgb"], d["lab"]
    rgb = TS.render(sid, z, "liver")[0]
    lab = TS.to_display(TS.volume(sid)[1][:, :, z]).astype(np.uint8)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, rgb=rgb, lab=lab)
    return rgb, lab


def rendered_p(sid, z, pres):
    """As rendered(), in a presentation; c1+native is the original cache."""
    if pres in (None, "c1+native"):
        return rendered(sid, z)
    f = P3 / f"features/cache_{pres.replace('+', '_')}" / f"{sid}_z{z:03d}.npz"
    if f.exists():
        d = np.load(f)
        return d["rgb"], d["lab"]
    rgb, lab = TS.present(sid, z, pres)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, rgb=rgb, lab=lab)
    return rgb, lab


def cell_counts(mask, gh, gw):
    """Pixels per cell of a gh x gw grid laid uniformly over the whole image, row-major (the cell layout of
    `tracefix.faults.cells`)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    return np.bincount(np.minimum((ys * gh) // h, gh - 1) * gw + np.minimum((xs * gw) // w, gw - 1),
                       minlength=gh * gw).astype(np.int32)


def labels(sid, z, grid, pres=None):
    """Organ token counts [n_organs, T] and each target's own token counts {target: [T]} on a (gh, gw) grid."""
    gh, gw = (grid, grid) if np.isscalar(grid) else grid
    lab = rendered_p(sid, z, pres)[1]
    per_t = {t: cell_counts(lab == TS.label_id(t), gh, gw) for t in TS.TARGETS}
    return np.stack([sum(per_t[t] for t in ORGANS[o]) for o in ORGANS]), per_t


def slice_sets(hosts=False):
    if hosts:
        h = json.loads((P3 / "cohorts/totalseg_hosts.json").read_text())["cases"]
        return {"hosts": sorted({(f"{c['case_id']}_z{c['z']:03d}", c["case_id"], c["z"]) for c in h})}
    surv = json.loads((P3 / "cohorts/totalseg_dev.json").read_text())["cases"]
    return {"probe": [(r["key"], r["case_id"], r["z"]) for r in json.loads(PROBE_COH.read_text())["slices"]],
            "survey": sorted({(f"{c['case_id']}_z{c['z']:03d}", c["case_id"], c["z"]) for c in surv})}


def cache():
    rows = [r for v in slice_sets().values() for r in v]
    for n, (_, sid, z) in enumerate(rows, 1):
        rendered(sid, z)
        if n % 100 == 0:
            print(f"  cached {n}/{len(rows)}", flush=True)
    print(f"cache: {len(rows)} slices -> {CACHE}")


def tag(b):
    return b if isinstance(b, str) else f"b{b:02d}"


def taps():
    """The taps of `vision_features`, plus the merged tokens the language model receives (projected like every other
    tap)."""
    sys.path.insert(0, str(P2T)); import vision_features as F
    import torch

    class QwenMerged(F.QwenTap):
        def __init__(self, key, blocks):
            super().__init__(key, blocks)
            self.vis.register_forward_hook(lambda m, i, o: self.cap.__setitem__(READ, o.pooler_output.detach()))

        def __call__(self, rgb):
            out = super().__call__(rgb)
            h = self.cap[READ]                                   # merger output, raster order (reverse window index)
            assert h.shape[0] == self.G * self.G, h.shape
            out[READ] = F.project(h)
            return out

    class SiglipMerged(F.SiglipTap):
        def __init__(self, key, blocks):                         # SiglipTap.__init__, keeping the projector too
            from transformers import AutoModelForImageTextToText, AutoProcessor
            path = F.resolve(key)
            self.proc = AutoProcessor.from_pretrained(path)
            full = AutoModelForImageTextToText.from_pretrained(path, dtype=F.DTYPE)
            self.vt = full.model.vision_tower.to(F.DEVICE).eval()
            self.mmp = full.model.multi_modal_projector.to(F.DEVICE).eval()
            del full
            self.layers = (self.vt.vision_model if hasattr(self.vt, "vision_model") else self.vt).encoder.layers
            self.blocks, self.cap = list(blocks), {}
            self.hooks = [self.layers[i].register_forward_hook(self._mk(i)) for i in self.blocks]
            self.vt.register_forward_hook(lambda m, i, o: self.cap.__setitem__(READ, self.mmp(o.last_hidden_state).detach()))

        @torch.no_grad()
        def __call__(self, rgb):
            out = super().__call__(rgb)
            h = self.cap[READ][0]                                # projector output, 16 x 16 raster (avg-pooled)
            assert h.shape[0] == self.G * self.G, h.shape
            out[READ] = F.project(h)
            return out

    class LensNative(QwenMerged):
        """LENS's own input: smart_resize (factor 28, max 1e6 pixels) as `lens_model.preprocess`; rectangular grid."""
        @torch.no_grad()
        def __call__(self, rgb):
            from PIL import Image
            from qwen_vl_utils import smart_resize
            from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import get_vision_window_index
            h, w = rgb.shape[:2]
            rh, rw = smart_resize(h, w, 28, max_pixels=1000000)
            inp = self.proc.image_processor(images=[Image.fromarray(rgb).resize((rw, rh))], return_tensors="pt")
            pv, thw = inp["pixel_values"].to(F.DEVICE, F.DTYPE), inp["image_grid_thw"].to(F.DEVICE)
            self.cap.clear()
            self.vis(pv, grid_thw=thw)
            m = self.vis.spatial_merge_size
            wi, _ = get_vision_window_index(thw, spatial_merge_size=m, window_size=self.vis.window_size,
                                            patch_size=self.vis.patch_size, kwargs={})
            inv = torch.argsort(wi)
            gh, gw = int(thw[0, 1]) // m, int(thw[0, 2]) // m
            out = {i: F.project(self.cap[i].reshape(self.cap[i].shape[0] // (m * m), m * m, -1)[inv].mean(1)) for i in self.blocks}
            assert self.cap[READ].shape[0] == gh * gw, (self.cap[READ].shape, gh, gw)
            out[READ] = F.project(self.cap[READ])
            out["grid"] = (gh, gw)
            return out

    return {"vr": QwenMerged, "lens": LensNative, "medreasoner": QwenMerged, "medgemma": SiglipMerged}


def extract(model, hosts=False):
    feats = [READ] if hosts else [READ] + BLOCKS[model]
    tap = taps()[model](model, BLOCKS[model])
    out = P3 / f"features/{model}"; out.mkdir(parents=True, exist_ok=True)
    for name, rows in slice_sets(hosts).items():
        X, Y, keys, grids, t0 = {b: [] for b in feats}, [], [], [], time.time()
        for n, (k, sid, z) in enumerate(rows):
            f = tap(rendered(sid, z)[0])
            g = f.get("grid", (tap.G, tap.G))
            for b in feats:
                X[b].append(f[b])
            Y.append(labels(sid, z, g)[0].T); keys.append(k); grids.append(g)
            if (n + 1) % 100 == 0:
                print(f"  {model} {name} {n + 1}/{len(rows)} {(time.time() - t0) / (n + 1):.2f}s/slice", flush=True)
        off = np.cumsum([0] + [len(x) for x in Y])                # tokens of slice i: off[i]:off[i+1]
        for b in feats:
            np.savez_compressed(out / f"{name}_{tag(b)}.npz", X=np.concatenate(X[b]), y=np.concatenate(Y), offsets=off,
                                grids=np.array(grids), keys=np.array(keys))
        print(f"{model} {name}: {len(rows)} slices x {feats} -> {out}", flush=True)


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1.0                         # ranks (ties are rare)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def slices(path):
    """{slice key: (X [T, 256], Y [T, n_organs], (gh, gw))} from an extract file."""
    d = np.load(path)
    X, y, o, g = d["X"], d["y"], d["offsets"], d["grids"]           # each member decompressed once
    return {k: (X[o[i]:o[i + 1]], y[o[i]:o[i + 1]], tuple(g[i])) for i, k in enumerate(d["keys"].tolist())}


def save_probes(model, probes):
    """Probe weights (for reading planted-fault features later): features/<model>/probes.npz."""
    np.savez(P3 / f"features/{model}/probes.npz", **{f"{tag(b)}|{o}|{f}": getattr(p, f) for (b, o), p in probes.items()
                                                     for f in ("mu", "sd", "w", "b")})


def read(model):
    sys.path.insert(0, str(P2T)); from linear_probe import Probe
    fold = {r["key"]: r["fold"] for r in json.loads(PROBE_COH.read_text())["slices"]}
    choice, probes = {}, {}
    for b in [READ] + BLOCKS[model]:
        sl = slices(P3 / f"features/{model}/probe_{tag(b)}.npz")
        tr = [k for k in sl if fold[k] == "train"]; va = [k for k in sl if fold[k] == "val"]
        Xtr, Ytr = np.concatenate([sl[k][0] for k in tr]), np.concatenate([sl[k][1] for k in tr])
        Xva, Yva = np.concatenate([sl[k][0] for k in va]), np.concatenate([sl[k][1] for k in va])
        val_auc = {}
        for oi, o in enumerate(ORGANS):
            pr = Probe().fit(Xtr[None], Ytr[None, :, oi])                  # linear_probe.Probe; it pools all tokens
            s = pr.scores(Xva[None])[0]; yv = Yva[:, oi] > 0
            val_auc[o] = auroc(s[yv], s[~yv])
            probes[(b, o)] = pr
        choice[tag(b)] = val_auc
        if b == READ:                                            # per-slice AUROC on held-out slices: the p5 rule
            p5 = {}
            for oi, o in enumerate(ORGANS):
                per = [auroc(*(lambda s, y: (s[y], s[~y]))(probes[(b, o)].scores(sl[k][0][None])[0], sl[k][1][:, oi] > 0))
                       for k in va if (sl[k][1][:, oi] > 0).any()]
                p5[o] = float(np.percentile([v for v in per if v is not None], 5))
            auroc_p5 = p5
        print(f"{model} {tag(b)}: held-out token AUROC " + ", ".join(f"{o} {v:.3f}" for o, v in val_auc.items()), flush=True)
    best = READ
    sv = slices(P3 / f"features/{model}/survey_{tag(best)}.npz")
    cases = {}
    for c in json.loads((P3 / "cohorts/totalseg_dev.json").read_text())["cases"]:
        sk = f"{c['case_id']}_z{c['z']:03d}"
        xs, _, grid = sv[sk]
        _, per_t = labels(c["case_id"], c["z"], grid)
        own = per_t[c["target"]] > 0
        twin = np.zeros_like(own)
        for t in TS.TARGETS:
            if ORGAN_OF[t] == ORGAN_OF[c["target"]] and t != c["target"]:
                twin |= per_t[t] > 0
        s = probes[(best, ORGAN_OF[c["target"]])].scores(xs[None])[0]
        neg = ~own & ~twin
        top = int(np.argmax(np.where(own | neg, s, -np.inf)))
        r = rules(s, own, neg, auroc_p5[ORGAN_OF[c["target"]]])            # every candidate read rule
        cases[c["key"]] = {"auroc": auroc(s[own], s[neg]), "pointing": bool(own[top]), "top3": r["top3"],
                           "auroc_rule": r["auroc_rule"], "target_tokens": int(own.sum()),
                           "grid": list(map(int, grid)), "probe": ORGAN_OF[c["target"]]}
    save_probes(model, probes)
    out = {"model": NAMES[model], "read_at": READ, "auroc_p5": auroc_p5, "blocks": BLOCKS[model], "heldout_token_auroc": choice, "cases": cases}
    (P3 / f"results/survey/perception_{model}_totalseg_dev.json").write_text(json.dumps(out, indent=1))
    a = [v["auroc"] for v in cases.values() if v["auroc"] is not None]
    print(f"{model}: read at {best}; dev_a case AUROC median {np.median(a):.3f}, pointing {np.mean([v['pointing'] for v in cases.values()]):.2f}")


def load_probes(model):
    d = np.load(P3 / f"features/{model}/probes.npz")
    class P:
        pass
    out = {}
    for k in d.files:
        b, o, f = k.split("|")
        out.setdefault((b, o), P()).__dict__[f] = d[k]
    for p in out.values():
        p.scores = (lambda p: lambda X: ((X.astype(np.float32) - p.mu) / p.sd) @ p.w + p.b)(p)
    return out


def rules(s, own, neg, p5):
    """Every candidate read rule for one case: True = the target is readable."""
    order = np.argsort(np.where(own | neg, s, -np.inf))[::-1]
    a = auroc(s[own], s[neg])
    return {"pointing": bool(own[order[0]]), "top3": bool(own[order[:3]].any()), "auroc": a,
            "auroc_rule": a is not None and a >= p5}


def read_hosts(model):
    sys.path.insert(0, str(P3)); from tracefix import faults as FA
    probes, p5 = load_probes(model), json.loads((P3 / f"results/survey/perception_{model}_totalseg_dev.json").read_text())["auroc_p5"]
    sv = slices(P3 / f"features/{model}/hosts_{READ}.npz")
    res = {}
    for c in json.loads((P3 / "cohorts/totalseg_hosts.json").read_text())["cases"]:
        xs, _, grid = sv[f"{c['case_id']}_z{c['z']:03d}"]
        rgb, lab = rendered(c["case_id"], c["z"])
        _, per_t = labels(c["case_id"], c["z"], grid)
        own = per_t[c["target"]] > 0
        twin = np.zeros_like(own)
        for t in TS.TARGETS:
            if ORGAN_OF[t] == ORGAN_OF[c["target"]] and t != c["target"]:
                twin |= per_t[t] > 0
        neg, o = ~own & ~twin, ORGAN_OF[c["target"]]
        pr = probes[(READ, o)]
        import torch
        xf = FA.overwrite(torch.from_numpy(xs.astype(np.float32)), own, FA.cells(FA.body(rgb), *grid)).numpy()
        res[c["key"]] = {"untouched": rules(pr.scores(xs), own, neg, p5[o]), "F2": rules(pr.scores(xf), own, neg, p5[o]),
                         "grid": list(map(int, grid)), "target_tokens": int(own.sum())}
    outp = P3 / f"results/planted/perception_{model}.json"; outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps({"model": NAMES[model], "auroc_p5": p5, "cases": res}, indent=1))
    for r in ("pointing", "top3", "auroc_rule"):
        print(f"{model} {r}: readable untouched {np.mean([v['untouched'][r] for v in res.values()]):.2f}, "
              f"under F2 {np.mean([v['F2'][r] for v in res.values()]):.2f}")


def extract_b(model, coh_name="totalseg_b", set_name="surveyB"):
    """Merged-token features in the model's presentation, by default of cohort B. With coh_name totalseg_c1_devb /
    set_name surveyC1: the slices of the design split's evaluation cohort, for the perception read of the stage walk."""
    pres = TS.PRESENTATION[model]
    tap = taps()[model](model, BLOCKS[model])
    out = P3 / f"features/{model}"; out.mkdir(parents=True, exist_ok=True)
    coh = json.loads((P3 / f"cohorts/{coh_name}.json").read_text())["cases"]
    sets = {set_name: sorted({(f"{c['case_id']}_z{c['z']:03d}", c["case_id"], c["z"]) for c in coh})}
    if pres != "c1+native":
        sets["probeB"] = [(r["key"], r["case_id"], r["z"]) for r in json.loads(PROBE_COH.read_text())["slices"]]
    for name, rows in sets.items():
        if (out / f"{name}_{READ}.npz").exists():
            print(f"{model} {name}: exists, skipped"); continue
        X, Y, keys, grids, t0 = [], [], [], [], time.time()
        for n, (k, sid, z) in enumerate(rows):
            f = tap(rendered_p(sid, z, pres)[0])
            g = f.get("grid", (tap.G, tap.G))
            X.append(f[READ]); Y.append(labels(sid, z, g, pres)[0].T); keys.append(k); grids.append(g)
            if (n + 1) % 100 == 0:
                print(f"  {model} {name} {n + 1}/{len(rows)} {(time.time() - t0) / (n + 1):.2f}s/slice", flush=True)
        off = np.cumsum([0] + [len(x) for x in Y])
        np.savez_compressed(out / f"{name}_{READ}.npz", X=np.concatenate(X), y=np.concatenate(Y), offsets=off,
                            grids=np.array(grids), keys=np.array(keys))
        print(f"{model} {name}: {len(rows)} slices ({pres}) -> {out}", flush=True)


def read_b(model, coh_name="totalseg_b", set_name="surveyB"):
    sys.path.insert(0, str(P2T)); from linear_probe import Probe
    pres = TS.PRESENTATION[model]
    fold = {r["key"]: r["fold"] for r in json.loads(PROBE_COH.read_text())["slices"]}
    sl = slices(P3 / f"features/{model}/{'probe' if pres == 'c1+native' else 'probeB'}_{READ}.npz")
    tr = [k for k in sl if fold[k] == "train"]; va = [k for k in sl if fold[k] == "val"]
    Xtr, Ytr = np.concatenate([sl[k][0] for k in tr]), np.concatenate([sl[k][1] for k in tr])
    probes, p5, val_auc = {}, {}, {}
    for oi, o in enumerate(ORGANS):
        pr = Probe().fit(Xtr[None], Ytr[None, :, oi]); probes[o] = pr
        Xva, Yva = np.concatenate([sl[k][0] for k in va]), np.concatenate([sl[k][1] for k in va])
        sc = pr.scores(Xva[None])[0]; val_auc[o] = auroc(sc[Yva[:, oi] > 0], sc[Yva[:, oi] <= 0])
        per = [auroc(*(lambda s, y: (s[y], s[~y]))(pr.scores(sl[k][0][None])[0], sl[k][1][:, oi] > 0))
               for k in va if (sl[k][1][:, oi] > 0).any()]
        p5[o] = float(np.percentile([v for v in per if v is not None], 5))
    sv = slices(P3 / f"features/{model}/{set_name}_{READ}.npz")
    cases = {}
    for c in json.loads((P3 / f"cohorts/{coh_name}.json").read_text())["cases"]:
        xs, _, grid = sv[f"{c['case_id']}_z{c['z']:03d}"]
        _, per_t = labels(c["case_id"], c["z"], grid, pres)
        own = per_t[c["target"]] > 0
        twin = np.zeros_like(own)
        for t in TS.TARGETS:
            if ORGAN_OF[t] == ORGAN_OF[c["target"]] and t != c["target"]:
                twin |= per_t[t] > 0
        o = ORGAN_OF[c["target"]]
        s = probes[o].scores(xs[None])[0]
        r = rules(s, own, ~own & ~twin, p5[o])
        cases[c["key"]] = {**r, "target_tokens": int(own.sum()), "grid": list(map(int, grid)), "probe": o}
    out = {"model": NAMES[model], "presentation": pres, "read_at": READ, "auroc_p5": p5, "heldout_token_auroc": val_auc,
           "note": "survey cohort" if coh_name == "totalseg_b" else "evaluation cohort", "cases": cases}
    (P3 / f"results/survey/perception_{model}_{coh_name}.json").write_text(json.dumps(out, indent=1))
    print(f"{model} ({pres}): held-out token AUROC " + ", ".join(f"{o} {v:.3f}" for o, v in val_auc.items() if v is not None))
    print(f"{model}: {coh_name} top-3 readable {np.mean([v['top3'] for v in cases.values()]):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("cohort", "cache", "extract", "read", "extract-hosts", "read-hosts", "extract-b", "read-b", "extract-c1", "read-c1")); ap.add_argument("model", nargs="?")
    ap.add_argument("--p", type=int, default=20)
    ap.add_argument("--cohort", default="totalseg_c1_devb")   # extract-c1 / read-c1: the evaluation cohort to read
    a = ap.parse_args()
    c1set = "surveyC1" if a.cohort == "totalseg_c1_devb" else f"survey_{a.cohort}"   # probes: the design-split fit
    {"cohort": lambda: cohort(a.p), "cache": cache, "extract": lambda: extract(a.model), "read": lambda: read(a.model),
     "extract-hosts": lambda: extract(a.model, True), "read-hosts": lambda: read_hosts(a.model),
     "extract-b": lambda: extract_b(a.model), "read-b": lambda: read_b(a.model),
     "extract-c1": lambda: extract_b(a.model, a.cohort, c1set),
     "read-c1": lambda: read_b(a.model, a.cohort, c1set)}[a.cmd]()
