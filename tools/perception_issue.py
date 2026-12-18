#!/usr/bin/env python3
"""Perception check, issue level (design split only). Is a failure's organ not encoded (P1), encoded only when enlarged
(P2), or encoded (perception is not the failing stage)?

Read: the top-3 read of each model's organ probe on the tokens its language model receives, at x1 (the model's own
input) and in the oracle zoom window (`zoom_probe.window_frame`: side max(64, 2 x the target's box), resized to 512).
Outcome: the zoom probe's results, i.e. whether the model, run end to end on the oracle zoom window, reaches
Dice >= 0.5 (a rescue; Dice from results/zoom/<model>.jsonl, against the Dice in the model's chosen presentation).
  probe validity at zoom   val-fold probe slices, a zoom window around each probe organ present: held-out token
                           AUROC >= 0.90 per organ, else the probes of the organs below the bar are refit on
                           train-fold slices at x1 + their zoom windows
  natural                  the 75 zoom-probe cases (target < 769 px): read at x1 and zoom; P1 / P2 / perceived
  planted P1 (F2)          the target's tokens overwritten with the mean of body tokens at x1 AND zoom -> must read P1
                           (>= 75 % of the cases whose untouched zoom read passed)
  planted P2 (pad)         the x1 input padded into a 2 x canvas (pixels intact): readable-at-x1 cases that become
                           unreadable (supporting; partly by construction)
The read-out (--read) also tests whether the oracle zoom rescues P2 failures more often than P1 failures (pooled over
models, scan-bootstrap 95 % CI above 0) and, post-hoc and descriptive, compares the rescue of failures readable at x1
with that of unreadable ones. P2 is a negative result and is not used (the probe on zoom windows misses its validity
bar for small organs in three models, and the oracle zoom does not rescue the failures read P2 more often than the
others); the perception check uses the x1 read alone.
Usage: perception_issue.py <model> [--limit N] | --read   -> results/perception/issue_<model>.json, issue_c1.{json,md}
       (--limit N: a smoke run of the per-case path on N cases, without the validity step -> issue_<model>_smoke.json)
"""
import collections, json, os, pathlib, sys, time
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
import perception_probe as PP

OUT = P3 / "results/perception"
NAMES = PP.NAMES
VALID = 0.90


def grid_counts(lab, gh, gw):
    return {t: PP.cell_counts(lab == TS.label_id(t), gh, gw) for t in TS.TARGETS}


def masks(per_t, target):
    own = per_t[target] > 0
    twin = np.zeros_like(own)
    for t in TS.TARGETS:
        if PP.ORGAN_OF.get(t) == PP.ORGAN_OF.get(target) and t != target:
            twin |= per_t[t] > 0
    return own, ~own & ~twin


def fit(X, Y):
    sys.path.insert(0, str(PP.P2T)); from linear_probe import Probe
    return {o: Probe().fit(X[None], Y[None, :, oi]) for oi, o in enumerate(PP.ORGANS)}


def pad2(rgb):
    h, w = rgb.shape[:2]
    out = np.zeros((2 * h, 2 * w, 3), rgb.dtype)
    out[h // 2:h // 2 + h, w // 2:w // 2 + w] = rgb
    return out


def run(model, limit):
    import torch
    import zoom_probe as ZP
    from tracefix import faults as FA
    OUT.mkdir(parents=True, exist_ok=True)
    pres = TS.PRESENTATION[model]; win = pres.split("+")[0]
    tap = PP.taps()[model](model, [])
    feat = lambda rgb: (lambda f: (f[PP.READ], tuple(f.get("grid", (tap.G, tap.G)))))(tap(rgb))
    # probes in the model's presentation, train fold (as read / read_b)
    fold = {r["key"]: r["fold"] for r in json.loads(PP.PROBE_COH.read_text())["slices"]}
    src = P3 / f"features/{model}/{'probeB' if pres != 'c1+native' else 'probe'}_{PP.READ}.npz"
    sl = PP.slices(src)
    tr = [k for k in sl if fold[k] == "train"]; va = [k for k in sl if fold[k] == "val"]
    Xtr, Ytr = np.concatenate([sl[k][0] for k in tr]), np.concatenate([sl[k][1] for k in tr])
    probes = fit(Xtr, Ytr)
    coh = {r["key"]: r for r in json.loads(PP.PROBE_COH.read_text())["slices"]}
    # zoom windows of probe slices: one per probe organ present (its largest member target), labels per organ.
    # Features cached per model and fold (features/<model>/zoomwin_<fold>.pkl), so no window is computed twice.
    import pickle
    def windows(keys, tag, organs=None):
        cf = P3 / f"features/{model}/zoomwin_{tag}.pkl"
        cache = pickle.loads(cf.read_bytes()) if cf.exists() else {}
        rows, new = [], 0
        for k in keys:
            r = coh[k]; _, lab = PP.rendered(r["case_id"], r["z"])
            for o, ts in PP.ORGANS.items():
                if organs is not None and o not in organs:
                    continue
                present = [(int((lab == TS.label_id(t)).sum()), t) for t in ts]
                a, t = max(present)
                if a < 50:
                    continue
                if (k, o) not in cache:
                    rgb, lb, _ = ZP.window_frame(r["case_id"], r["z"], t, win)
                    X, g = feat(rgb)
                    cache[(k, o)] = (X, np.stack([sum(PP.cell_counts(lb == TS.label_id(x), *g) for x in PP.ORGANS[oo])
                                                  for oo in PP.ORGANS]).T)
                    new += 1
                    if new % 50 == 0:
                        cf.write_bytes(pickle.dumps(cache)); print(f"  {tag} zoom windows cached: {len(cache)}", flush=True)
                rows.append((o,) + tuple(cache[(k, o)]))
        if new:
            cf.write_bytes(pickle.dumps(cache))
        return rows
    t0 = time.time()
    val, refit, zprobes = {}, [], probes
    if not limit:                                         # the smoke (--limit) tests the per-case path only
        vw = windows(va, "val")
        val = {}
        for oi, o in enumerate(PP.ORGANS):
            sub = [(X, Y) for oo, X, Y in vw if oo == o]
            if sub:
                X = np.concatenate([x for x, _ in sub]); y = np.concatenate([y[:, oi] for _, y in sub]) > 0
                s = probes[o].scores(X[None])[0]
                val[o] = PP.auroc(s[y], s[~y])
        refit = [o for o, v in val.items() if v is not None and v < VALID]
        zprobes = dict(probes)
        if refit:          # fallback: the probes of the organs below the bar are refit on x1 + their zoom windows
            sys.path.insert(0, str(PP.P2T)); from linear_probe import Probe
            tw = windows(tr, "train", organs=set(refit))
            for o in refit:
                oi = list(PP.ORGANS).index(o)
                sub = [(X, Y) for oo, X, Y in tw if oo == o]
                Xz = np.concatenate([Xtr] + [X for X, _ in sub]); yz = np.concatenate([Ytr[:, oi]] + [Y[:, oi] for _, Y in sub])
                zprobes[o] = Probe().fit(Xz[None], yz[None])
                sub = [(X, Y) for oo, X, Y in vw if oo == o]
                X = np.concatenate([x for x, _ in sub]); y = np.concatenate([y[:, oi] for _, y in sub]) > 0
                s = zprobes[o].scores(X[None])[0]
                val[o + " (refit)"] = PP.auroc(s[y], s[~y])
    print(f"{model}: zoom validity {val}; refit {refit}; {time.time() - t0:.0f}s", flush=True)
    res = {}
    cases = ZP.cases()[: limit or None]
    for c in cases:
        o = PP.ORGAN_OF.get(c["target"])
        if o is None:
            continue
        rgb, lab = PP.rendered_p(c["case_id"], c["z"], pres)
        X1, g1 = feat(rgb); own1, neg1 = masks(grid_counts(lab, *g1), c["target"])
        zr, zl, _ = ZP.window_frame(c["case_id"], c["z"], c["target"], win)
        Xz, gz = feat(zr); ownz, negz = masks(grid_counts(zl, *gz), c["target"])
        pr, prz = probes[o], zprobes[o]
        read = lambda p, X, own, neg: PP.rules(p.scores(X[None])[0], own, neg, -1.0)["top3"] if own.any() else None
        f2 = lambda X, img, own, g: FA.overwrite(torch.from_numpy(X.astype(np.float32)), own, FA.cells(FA.body(img), *g)).numpy()
        Xp, gp = feat(pad2(rgb)); ownp, negp = masks(grid_counts(np.pad(lab, ((lab.shape[0] // 2, lab.shape[0] - lab.shape[0] // 2),
                                                                                   (lab.shape[1] // 2, lab.shape[1] - lab.shape[1] // 2))), *gp), c["target"])
        res[c["key"]] = {"target": c["target"], "case_id": c["case_id"], "area_px": c["area_px"],
                         "x1": read(pr, X1, own1, neg1), "zoom": read(prz, Xz, ownz, negz),
                         "x1_F2": read(pr, f2(X1, rgb, own1, g1), own1, neg1) if own1.any() else None,
                         "zoom_F2": read(prz, f2(Xz, zr, ownz, gz), ownz, negz) if ownz.any() else None,
                         "pad": read(pr, Xp, ownp, negp), "tokens_x1": int(own1.sum()), "tokens_zoom": int(ownz.sum())}
        print(c["key"], {k: v for k, v in res[c["key"]].items() if k in ("x1", "zoom", "x1_F2", "zoom_F2", "pad")}, flush=True)
    (OUT / (f"issue_{model}_smoke.json" if limit else f"issue_{model}.json")).write_text(json.dumps({"model": NAMES[model], "zoom_validity": val, "refit": refit,
                                                          "cases": res}, indent=1))
    print(f"PERCEPTION ISSUE {model} complete")


def outcomes(model):
    """{case key: (Dice in the chosen presentation, Dice in the oracle zoom)} (as zoom_probe.summary)."""
    from tracefix import records as REC
    S = json.loads((P3 / "results/presentation/summary.json").read_text())
    ch = S[NAMES[model]]["chosen"]
    if ch == "c1+native":
        base = {r["case"]["key"]: r["mask"]["dice"] for r in REC.read(P3 / f"results/survey/{model}_totalseg_hosts.jsonl")
                if r["condition"] == "native"}
    else:
        base = {r["case"]["host_key"]: r["mask"]["dice"] for r in REC.read(P3 / f"results/presentation/{model}.jsonl")
                if r["case"]["presentation"] == ch}
    zm = {r["case"]["host_key"]: r["mask"]["dice"] for r in REC.read(P3 / f"results/zoom/{model}.jsonl")}
    return {k: (base[k], zm[k]) for k in base if k in zm}


def read():
    rng = np.random.default_rng(0)
    out, md = {}, ["# Perception · issue level (75 small-target dev_b cases)\n",
                   "read = frozen top-3 probe read on the tokens the language model receives; P1 not encoded (x1 and zoom fail), "
                   "P2 encoded only when enlarged (x1 fails, zoom passes), perceived (x1 passes)\n"]
    pool = []
    for model, name in NAMES.items():
        f = OUT / f"issue_{model}.json"
        if not f.exists():
            continue
        R = json.loads(f.read_text()); oc = outcomes(model)
        cls, rows = collections.Counter(), []
        f2 = [0, 0]; pad = [0, 0]
        for k, r in R["cases"].items():
            if r["x1"] is None or r["zoom"] is None or k not in oc:
                continue
            d1, dz = oc[k]
            c = "perceived" if r["x1"] else ("P2 encoded only when enlarged" if r["zoom"] else "P1 not encoded")
            if d1 < 0.5:
                cls[c] += 1; rows.append((r["case_id"], c, int(dz >= 0.5)))
            if r["zoom"] and r["x1_F2"] is not None and r["zoom_F2"] is not None:
                f2[1] += 1; f2[0] += int(not r["x1_F2"] and not r["zoom_F2"])
            if r["x1"] and r["pad"] is not None:
                pad[1] += 1; pad[0] += int(not r["pad"])
        gain = {c: [sum(z for _, cc, z in rows if cc == c), sum(1 for _, cc, _ in rows if cc == c)] for c in cls}
        out[name] = {"zoom_validity": R["zoom_validity"], "refit": R["refit"], "failures": dict(cls),
                     "zoom_rescue_by_class": gain, "planted_F2_P1": f2, "planted_pad_unreadable": pad}
        pool += [(f"{name}|{cid}", c, z) for cid, c, z in rows]
        out["cases_by_organ"] = dict(collections.Counter(PP.ORGAN_OF.get(r["target"], r["target"]) for r in R["cases"].values()))
        md.append(f"## {name}\n")
        md.append(f"- probe validity at zoom (held-out token AUROC, bar {VALID}): "
                  + ", ".join(f"{o} {v:.2f}" for o, v in R["zoom_validity"].items() if v is not None)
                  + (f"; refit for {R['refit']}" if R["refit"] else ""))
        md.append(f"- failures ({sum(cls.values())}): " + ", ".join(f"{c} {v}" for c, v in cls.items()))
        md.append("- oracle-zoom rescue by class: " + ", ".join(f"{c} {g[0]}/{g[1]}" for c, g in gain.items()))
        md.append(f"- planted P1 (F2 at x1 and zoom), read P1 where zoom was readable: {f2[0]}/{f2[1]}"
                  + (f" = {f2[0] / f2[1]:.0%} (required ≥ 75 %) {'✓' if f2[0] / f2[1] >= 0.75 else '✗'}" if f2[1] else ""))
        md.append(f"- planted P2 (2 × canvas), readable at x1 that become unreadable: {pad[0]}/{pad[1]} (supporting)\n")
    # pooled over models: is the oracle-zoom rescue higher for P2 than for P1 (CI above 0)?
    p2 = [(cid, z) for cid, c, z in pool if c.startswith("P2")]; p1 = [(cid, z) for cid, c, z in pool if c.startswith("P1")]
    if p2 and p1:
        est = np.mean([z for _, z in p2]) - np.mean([z for _, z in p1])

        def boot(cluster):
            ids = sorted({cluster(cid) for cid, c, _ in pool if not c.startswith("perceived")})
            by = collections.defaultdict(list)
            for cid, c, z in pool:
                if not c.startswith("perceived"):
                    by[cluster(cid)].append((c[:2], z))
            bs = []
            for _ in range(2000):
                s = [x for i in rng.choice(ids, len(ids)) for x in by[i]]
                a = [z for c, z in s if c == "P2"]; b = [z for c, z in s if c == "P1"]
                if a and b:
                    bs.append(np.mean(a) - np.mean(b))
            return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        # scan bootstrap pooled over models: one cluster per scan, holding that scan's failures from every model. The
        # interval with model x scan clusters (the same scan in two models counted as independent) is also recorded
        ci = boot(lambda cid: cid.split("|", 1)[1])
        ci_ms = boot(lambda cid: cid)
        out["pooled_gate"] = {"P2_rescue": [sum(z for _, z in p2), len(p2)], "P1_rescue": [sum(z for _, z in p1), len(p1)],
                              "diff": float(est), "ci": ci, "ci_model_x_scan_clusters": ci_ms}
        md.append(f"**Pooled check (agreement with the outcome):** oracle-zoom rescue P2 {sum(z for _, z in p2)}/{len(p2)} vs P1 "
                  f"{sum(z for _, z in p1)}/{len(p1)}; difference {est:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] "
                  f"{'✓' if ci[0] > 0 else '✗'}")
    # post-hoc, descriptive, no pass criterion: is the oracle zoom's rescue tied to the x1 read at all?
    pe = [z for _, c, z in pool if c.startswith("perceived")]; un = [z for _, c, z in pool if not c.startswith("perceived")]
    if pe and un:
        by = collections.defaultdict(list)
        for cid, c, z in pool:
            by[cid.split("|", 1)[1]].append((c.startswith("perceived"), z))
        ids, bs = sorted(by), []
        for _ in range(2000):
            s = [x for i in rng.choice(ids, len(ids)) for x in by[i]]
            a = [z for p, z in s if p]; b = [z for p, z in s if not p]
            if a and b:
                bs.append(np.mean(a) - np.mean(b))
        d, ci2 = float(np.mean(pe) - np.mean(un)), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out["posthoc_rescue_perceived_vs_unreadable"] = {"perceived": [int(sum(pe)), len(pe)], "unreadable": [int(sum(un)), len(un)],
                                                        "diff": d, "ci": ci2}
        md.append(f"*Post-hoc, descriptive:* oracle-zoom rescue of failures readable at x1 {int(sum(pe))}/{len(pe)} "
                  f"vs unreadable at x1 {int(sum(un))}/{len(un)}; difference {d:+.2f} [{ci2[0]:+.2f}, {ci2[1]:+.2f}] (scan bootstrap)")
    (OUT / "issue_c1.json").write_text(json.dumps(out, indent=1)); (OUT / "issue_c1.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "--read":
        read()
    else:
        m = sys.argv[1]
        if m == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY) and os.path.exists(LENS_PY) \
                and os.environ.get("PI_LENS_ENV") == "1":
            os.execv(LENS_PY, [LENS_PY] + sys.argv)
        run(m, int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--limit" else 0)
