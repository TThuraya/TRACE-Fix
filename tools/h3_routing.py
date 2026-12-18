#!/usr/bin/env python3
"""Test H3b, routing: does the pointing meter's verdict tell whether to repair the reasoning at all?

Edit the sentence (`rs`) and Restate the side (`lw`) meet in both halves:
  planted half   the effective planted sentences (the reasoning causes the failure by construction): Edit the
                 sentence vs Restate the side with the plant kept (`tools/h3_planted.py --arms lw`); primary outcome
                 the box back on the target's side, Dice >= 0.5 reported
  natural half   VisionReasoner failures decided before the reasoning whose rationale carries a wrong-side claim (the
                 test set of `tools/h3_natural.py`): Restate the side vs Edit the sentence; primary outcome resolved
                 (Dice >= 0.5), the mask back on the target's half reported
Crossover read: Edit the sentence minus Restate the side on the planted half, Restate the side minus Edit the sentence
on the natural half; if Restate the side won both halves it would simply be the better repair.
Results of Restate the side are reused from the repair runs of the cohort, the side-repair runs for H5
(`tools/h5_side_best.py`) and this script's own runs (same repair, same wording); missing ones run here.
On the design split (default) the read is descriptive.
Usage: h3_routing.py --run   |   h3_routing.py --read
       -> results/repair/h3route_{totalseg_c1_devb_vr.jsonl,devb.json,devb.md}
       [--cohort C --hosts C,C2] (the validation split): natural half on C (h3nat_C_vr.jsonl), planted half from
       h3_planted_vr_C.jsonl (hosts: the planted-host cohorts, to find the host scans); the planted-half CI is
       bootstrapped by host scan (on the design split: by host case) -> h3route_C_vr.jsonl, h3route_C.{json,md}
"""
import collections, json, pathlib, sys, time
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS

REF, KEY = "totalseg_c1_devb", "vr"
COH = sys.argv[sys.argv.index("--cohort") + 1] if "--cohort" in sys.argv else REF
HOSTS = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else [COH]
SFX = "" if COH == REF else "_" + COH
OUT = P3 / "results/repair"
FO = OUT / f"h3route_{COH}_{KEY}.jsonl"


def jl(f):
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def lw_choice():
    return json.loads((OUT / "devb_choices.json").read_text())["choices"]["lw"]["choice"]


def claim_set():
    """The test set of H3's natural half: failures decided before the reasoning where Edit the sentence acts (a run
    of `rs` exists) -> {key: rs row}."""
    return {r["key"]: r for r in jl(OUT / f"h3nat_{COH}_{KEY}.jsonl") if r["arm"] == "rs"}


def lw_rows(w):
    got = {}
    for f in (OUT / f"{COH}_{KEY}.jsonl", OUT / f"h5side_{COH}_{KEY}.jsonl", FO):
        for r in jl(f):
            if r["arm"] == "lw" and r.get("variant") == w:
                got.setdefault(r["key"], r)
    return got


def run():
    w, S = lw_choice(), claim_set()
    got = lw_rows(w)
    todo = [k for k in S if k not in got]
    print(f"claim set {len(S)}; L-W (wording {w}) reused {len(S) - len(todo)}; to run {len(todo)}", flush=True)
    if todo:
        import repair_run as RR
        model = RR.Model(KEY)
        coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{COH}.json").read_text())["cases"]}
        nat = {}
        for l in (P3 / f"results/laterality/{KEY}_{COH}.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["condition"] == "native":
                nat[r["case"]["key"]] = r
        pm = np.load(OUT / f"probe_maps_{KEY}{SFX}.npz")
        for k in todo:
            cs = RR.Case(coh[k], KEY, TS.PRESENTATION[KEY], nat[k],
                         np.load(P3 / f"results/laterality/masks/{KEY}/{k}.npz")["native"], pm[k])
            t0 = time.time()
            mk, info = RR.arm_lw(model, cs, w)
            row = {"key": k, "arm": "lw", "variant": w, **RR.score(cs, mk), "issue": S[k]["issue"],
                   "native_dice": S[k]["native_dice"], "info": {x: y for x, y in info.items() if x != "text"},
                   "secs": round(time.time() - t0, 1)}
            with open(FO, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(k, "lw", round(row["dice"], 3), f"{row['secs']}s", flush=True)
    print("H3 ROUTING run complete", flush=True)


def boot(a, b, groups, n=2000, seed=0):
    """Paired difference of means a - b, resampling groups (host scans / cases) with replacement -> [lo, hi]."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = collections.defaultdict(list)
    for i, g in enumerate(groups):
        idx[g].append(i)
    keys, rng, st = list(idx), np.random.default_rng(seed), []
    for _ in range(n):
        ii = [i for g in rng.choice(keys, len(keys)) for i in idx[g]]
        st.append(a[ii].mean() - b[ii].mean())
    return [round(float(np.percentile(st, 2.5)), 3), round(float(np.percentile(st, 97.5)), 3)]


def read():
    w = lw_choice()
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{COH}.json").read_text())["cases"]}
    hcoh = {c["key"]: c for h in HOSTS for c in json.loads((P3 / f"cohorts/{h}.json").read_text())["cases"]}
    out = {}
    md = [("# H3 routing preview (VisionReasoner, dev_b, descriptive)\n" if COH == REF else
           f"# H3b routing (VisionReasoner, {COH}; planted hosts {' + '.join(HOSTS)})\n"),
          "Same two arms in both halves: R-S edits the reasoning, L-W rewrites the request's side word to the image side.",
          "Routing prediction: R-S wins where the reasoning carries the fault (plants), L-W wins where the decision came",
          "before the reasoning (natural decided-before failures with a wrong-side claim).\n",
          "| half | n | R-S | L-W | R-S only | L-W only | predicted winner − other [95 % CI] | secondary: R-S / L-W |",
          "|---|---|---|---|---|---|---|---|"]
    # planted half
    by = collections.defaultdict(dict)
    for r in jl(OUT / f"h3_planted_vr{SFX}.jsonl"):
        by[(r["plant_id"], r["key"], r["kind"])][r["arm"]] = r
    for kind in ("side", "organ"):
        pr = [(k, v) for k, v in by.items() if k[2] == kind and "rs" in v and "lw" in v]
        if not pr:
            continue
        rs = [v["rs"]["side"] == 1 for _, v in pr]; lw = [v["lw"]["side"] == 1 for _, v in pr]
        ci = boot(rs, lw, [k[1] if COH == REF else hcoh[k[1]]["case_id"] for k, _ in pr])
        d_rs = sum(v["rs"]["dice"] >= 0.5 for _, v in pr); d_lw = sum(v["lw"]["dice"] >= 0.5 for _, v in pr)
        out[f"planted_{kind}"] = {"n": len(pr), "rs": int(sum(rs)), "lw": int(sum(lw)),
                                  "rs_only": int(sum(a and not b for a, b in zip(rs, lw))),
                                  "lw_only": int(sum(b and not a for a, b in zip(rs, lw))),
                                  "diff_rs_minus_lw": round(float(np.mean(rs) - np.mean(lw)), 3), "ci": ci,
                                  "rs_dice": d_rs, "lw_dice": d_lw}
        o = out[f"planted_{kind}"]
        md.append(f"| planted ({kind}), outcome box back on the target's side | {o['n']} | {o['rs']} | {o['lw']} | "
                  f"{o['rs_only']} | {o['lw_only']} | R-S − L-W {o['diff_rs_minus_lw']:+.3f} {ci} | Dice ≥ 0.5: {d_rs} / {d_lw} |")
    # natural half
    S, got = claim_set(), lw_rows(w)
    K = [k for k in S if k in got]
    if K:
        rs = [S[k]["dice"] >= 0.5 for k in K]; lw = [got[k]["dice"] >= 0.5 for k in K]
        ci = boot(lw, rs, [coh[k]["case_id"] for k in K])
        s_rs = sum(S[k].get("half_lab") == 1 for k in K); s_lw = sum(got[k].get("half_lab") == 1 for k in K)
        out["natural"] = {"n": len(K), "missing": len(S) - len(K), "rs": int(sum(rs)), "lw": int(sum(lw)),
                          "rs_only": int(sum(a and not b for a, b in zip(rs, lw))),
                          "lw_only": int(sum(b and not a for a, b in zip(rs, lw))),
                          "diff_lw_minus_rs": round(float(np.mean(lw) - np.mean(rs)), 3), "ci": ci,
                          "rs_side": s_rs, "lw_side": s_lw}
        o = out["natural"]
        md.append(f"| natural decided-before with a wrong-side claim, outcome resolved | {o['n']} | {o['rs']} | {o['lw']} | "
                  f"{o['rs_only']} | {o['lw_only']} | L-W − R-S {o['diff_lw_minus_rs']:+.3f} {ci} | "
                  f"mask on the target's half: {s_rs} / {s_lw} |")
    if "planted_side" in out and "natural" in out:
        p, n = out["planted_side"], out["natural"]
        out["crossover"] = bool(p["diff_rs_minus_lw"] > 0 and n["diff_lw_minus_rs"] > 0)
        out["crossover_both_ci"] = bool(p["ci"][0] > 0 and n["ci"][0] > 0)
        md.append(f"\nCrossover (R-S wins the planted half and L-W the natural half): {out['crossover']}; "
                  f"both CIs above 0: {out['crossover_both_ci']}. L-W wording {w}.")
    tag = "devb" if COH == REF else COH
    (OUT / f"h3route_{tag}.json").write_text(json.dumps(out, indent=1))
    (OUT / f"h3route_{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    read() if "--read" in sys.argv else run()
