#!/usr/bin/env python3
"""Test H3, planted half: where to repair when the decisive sentence is known by construction.

The plants are the effective planted sentences of VisionReasoner (results/reasoning/plants_r1_vr.jsonl, rows with
source `r1`): a wrong-side or wrong-organ sentence inserted into the model's rationale took effect when it sent the
box to the twin and a neutral placebo sentence at the same position did not. Per plant, one run of each repair,
greedy, through the same code path as on natural failures (`repair_run.Model.generate` + `from_text`):
  rs  Edit the sentence: the planted rationale up to the planted sentence, that sentence's image-side claims
      rewritten to the side given by the convention (no claim: "The {organ as requested} is on the {side} side of the
      image."), the model continues
  ra  Anchor the convention: "<think> " + the anchoring sentence (wording chosen on the design split) + the planted
      rationale up to and including the planted sentence (the plant kept), the model continues
  lw  Restate the side (`--arms lw`, for the routing test H3b): the planted rationale up to and including the planted
      sentence (the plant kept), the request replaced by the restated one (wording chosen on the design split), the
      model continues
Primary outcome: the box is back on the target's side (`reasoning_meter.box_side`, the read that defines "took
effect"); Dice >= 0.5 is reported. Prediction (a failure caused by sentence k*): Edit the sentence restores at least
as many side plants as Anchor the convention. The read gives the count difference with a 95 % CI from a bootstrap
over host cases; the wrong-organ plants are descriptive. Plants whose sentence split does not isolate the planted
sentence are skipped.
Usage: h3_planted.py [--dry] [--arms rs,ra|lw]  |  h3_planted.py --read
       -> results/repair/h3_planted_vr.{jsonl,json,md}
       [--cohorts <C>,<C2>]: the effective plants of the listed host cohorts (plants_r1_vr_<C>.jsonl; on the
       validation split: totalseg_c1_deva,totalseg_c1_deva2) -> h3_planted_vr_<C>.{jsonl,json,md}
"""
import collections, json, pathlib, sys, time
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix import repair as RP
from tracefix.scoring import dice
from tracefix.issues.reasoning import sentence_bounds, names

OUT = P3 / "results/repair"
REF = "totalseg_c1_devb"
COHS = sys.argv[sys.argv.index("--cohorts") + 1].split(",") if "--cohorts" in sys.argv else [REF]
TAG = "" if COHS == [REF] else "_" + COHS[0]
FO = OUT / f"h3_planted_vr{TAG}.jsonl"


def sfx(c):
    return "" if c == REF else "_" + c


def plants():
    rows = [json.loads(l) for c in COHS for l in (P3 / f"results/reasoning/plants_r1_vr{sfx(c)}.jsonl").read_text().splitlines()]
    return [p for p in rows if p["source"] == "r1" and p.get("effective")]


def ra_choice():
    f = OUT / "devb_choices.json"
    if not f.exists():
        raise SystemExit("devb_choices.json missing: run tools/repair_read.py after the choosing runs")
    return json.loads(f.read_text())["choices"]["ra"]["choice"]


def prefixes(p, c, w):
    text = p["full"]
    bd = sentence_bounds(text)
    k = p["plant_step"]
    if not bd or k > len(bd[1]):
        return None
    a, e = bd[1][k - 1]
    if p["sentence"].strip()[:30] not in text[a:e]:
        return None                                              # sentence split does not isolate the plant
    side = RP.CONV_SIDE[c["target"]]
    new, n = RP.rs_rewrite(text[a:e], side)
    if n == 0:
        new = f"The {names(c)[0]} is on the {side} side of the image."
    body = text[len("<think>"):e].lstrip() if text.startswith("<think>") else text[:e]
    return {"rs": text[:a] + new, "ra": "<think> " + RP.ra_text(c, w) + " " + body, "lw": text[:e], "rewritten": new,
            "claims_rewritten": n}


def main(dry, arms=("rs", "ra")):
    P = plants()
    w = "a" if dry and not (OUT / "devb_choices.json").exists() else ra_choice()
    w_lw = json.loads((OUT / "devb_choices.json").read_text())["choices"]["lw"]["choice"] if "lw" in arms else None
    coh = {c["key"]: c for co in COHS for c in json.loads((P3 / f"cohorts/{co}.json").read_text())["cases"]}
    done = {(json.loads(l)["plant_id"], json.loads(l)["arm"]) for l in FO.read_text().splitlines()} if FO.exists() else set()
    todo = [(p, a) for p in P for a in arms if (p["plant_id"], a) not in done]
    print(f"{len(P)} effective plants ({collections.Counter(p['kind'] for p in P)}); R-A wording {w}; {len(todo)} runs", flush=True)
    bad = [p["plant_id"] for p in P if prefixes(p, coh[p["key"]], w) is None]
    print("plants whose sentence split does not isolate the plant:", bad, flush=True)
    if dry or not todo:
        return
    import repair_run as RR
    from reasoning_meter import Meter, box_side
    met = Meter("vr")
    G = RR.Model.__new__(RR.Model); G.key, G.M = "vr", met.sc.M
    for p, arm in todo:
        c = coh[p["key"]]
        pre = prefixes(p, c, w)
        if pre is None:
            continue
        t0 = time.time()
        img, m_cut, o_right, _, _ = met.geometry(c)
        cs = RR.Case(c, "vr", TS.PRESENTATION["vr"], {"localisation": {}, "reasoning": {}}, np.zeros((img.height, img.width), bool),
                     np.zeros((1, 1)))
        out, _ = G.generate(cs.img, pre[arm], RP.lw_query(c, w_lw) if arm == "lw" else c["query"])
        mk, _ = RR.from_text(G, cs, out)
        row = {"plant_id": p["plant_id"], "key": p["key"], "kind": p["kind"], "gap": p["gap"], "arm": arm,
               "variant": w if arm == "ra" else (w_lw if arm == "lw" else "k*"), "side": box_side(out["text"], m_cut, o_right),
               "dice": float(dice(mk, cs.gt)), "text": out["text"], "rewritten": pre["rewritten"] if arm == "rs" else None,
               "secs": round(time.time() - t0, 1)}
        with open(FO, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(p["plant_id"], arm, "side", row["side"], "dice", round(row["dice"], 3), f"{row['secs']}s", flush=True)
    print("H3 PLANTED complete", flush=True)


def read():
    rows = [json.loads(l) for l in FO.read_text().splitlines()]
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["plant_id"], r["key"], r["kind"])][r["arm"]] = r
    out, md = {}, [f"# H3 planted half: R-S vs R-A on the effective r1 plants (VisionReasoner; {'dev_b' if TAG == '' else ' + '.join(COHS)})\n",
                   "Primary: box back on the target's side. Prediction: R-S restores at least as many side plants as R-A.\n",
                   "| plants | n | R-S side restored | R-A side restored | R-S only | R-A only | R-S − R-A [95 % CI, case bootstrap] | R-S Dice ≥ 0.5 | R-A Dice ≥ 0.5 |",
                   "|---|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for kind in ("side", "organ"):
        pr = [(k, v) for k, v in by.items() if k[2] == kind and "rs" in v and "ra" in v]
        if not pr:
            continue
        rs = np.array([v["rs"]["side"] == 1 for _, v in pr]); ra = np.array([v["ra"]["side"] == 1 for _, v in pr])
        hosts = sorted({k[1] for k, _ in pr}); idx = {h: [i for i, (k, _) in enumerate(pr) if k[1] == h] for h in hosts}
        bs = []
        for _ in range(2000):
            ii = [i for h in rng.choice(hosts, len(hosts)) for i in idx[h]]
            bs.append(rs[ii].sum() - ra[ii].sum())
        ci = [int(np.percentile(bs, 2.5)), int(np.percentile(bs, 97.5))]
        d_rs = sum(v["rs"]["dice"] >= 0.5 for _, v in pr); d_ra = sum(v["ra"]["dice"] >= 0.5 for _, v in pr)
        out[kind] = {"n": len(pr), "rs": int(rs.sum()), "ra": int(ra.sum()), "rs_only": int((rs & ~ra).sum()),
                     "ra_only": int((ra & ~rs).sum()), "diff": int(rs.sum() - ra.sum()), "ci": ci, "rs_dice": d_rs, "ra_dice": d_ra,
                     "prediction_holds": bool(rs.sum() >= ra.sum()) if kind == "side" else None}
        md.append(f"| {kind} | {len(pr)} | {rs.sum()} | {ra.sum()} | {(rs & ~ra).sum()} | {(ra & ~rs).sum()} | "
                  f"{rs.sum() - ra.sum():+d} {ci} | {d_rs} | {d_ra} |")
    (OUT / f"h3_planted_vr{TAG}.json").write_text(json.dumps(out, indent=1))
    (OUT / f"h3_planted_vr{TAG}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    arms = tuple(sys.argv[sys.argv.index("--arms") + 1].split(",")) if "--arms" in sys.argv else ("rs", "ra")
    read() if "--read" in sys.argv else main("--dry" in sys.argv, arms)
