#!/usr/bin/env python3
"""Pointing meter (reasoning check) on the native cells of an evaluation cohort and on planted sentences.

Default cohort: the evaluation cohort of the design split (`totalseg_c1_devb`). Phases (--phase; `all` runs `natural`
and `plant`, while `empty` and `plant_r1` run only when named):
  natural   every native failure (Dice < 0.5) and 30 seeded successes: S_0 .. S_K along the model's own rationale
  plant     the first planted check: two planted sentences per case at two seeded gaps of the model's own native
            rationale (wrong side or wrong organ, alternating by case); the model writes its answer from the planted
            rationale (`with_rationale`, prefix verbatim). A plant is effective (took effect) when the native box is on
            the target's side and the planted box on the twin's; the meter then reads every effective plant and up to
            40 others
  empty     check m1b, k = 0 fidelity: for every metered native cell, the greedy answer written after an empty
            rationale, from the token ids the meter read S_0 on -> results/reasoning/empty_<model>.jsonl
  plant_r1  the placebo-controlled planted check (r1): the neutral sentence (no side, no organ) at the same gap for
            every effective plant of the first check; fresh plants at every gap not used before (up to 4 per case,
            seeded) of every case whose native box is on the target's side: wrong-side plants, except that liver /
            spleen cases (twins whose names carry no side word) alternate wrong-organ and wrong-side plants by gap;
            a plant whose box goes to the twin is generated again with the neutral sentence at the same gap;
            effective = planted box on the twin's side and placebo box on the target's; the meter reads every
            effective plant and up to 40 others -> results/reasoning/{plants_r1,meter_r1}_<model>.jsonl
--check N runs no phase: for the first N cases it re-reads the stored native side readouts of the design split
(results/laterality/side_probs_<model>_totalseg_c1_devb.jsonl), which the side reader must reproduce, and prints the
meter's S_0 and S_K next to them.
Records results/reasoning/{meter,plants}_<model>.jsonl (resumable). The `natural` phase needs the Dice per case from
results/laterality/c1_<cohort>.json (laterality_read.py).
Usage: reasoning_meter.py <vr|medreasoner> [--phase natural|plant|all|empty|plant_r1] [--limit N] [--check N]
       [--cohort C]
--cohort C: another cohort built by the same case rule (e.g. the evaluation cohort of the validation split); outputs
get the suffix _<cohort> and the files of the design split stay untouched. `plant_r1` reads the plants of the first
check on the same cohort when they exist (required on the design split): they get the placebo and their gaps are not
reused. Without them, as on a cohort where the first check was not run, every gap is free.
"""
import argparse, collections, hashlib, json, pathlib, re, sys, time
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3 / "tools"))
import split_guard  # noqa: E402  (test-split guard)
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools")); sys.path.insert(0, str(P3 / "backbones"))
from tracefix.data import totalseg as TS
from tracefix.issues.sidepref import Scorer, FRAME
from tracefix.issues.sideprob import SideProb, answer_prefix, stored_x0, own_mid, own_tokens
from tracefix.issues.reasoning import sentence_bounds, names, claims
from side_score import cell
from c1b_read import frame
from mirror_position import midline

L, OUT = P3 / "results/laterality", P3 / "results/reasoning"
REF = "totalseg_c1_devb"
BOX = re.compile(r'"bbox(?:_2d)?"\s*:\s*\[\s*(\d+(?:\.\d+)?)\s*,\s*\d+(?:\.\d+)?\s*,\s*(\d+(?:\.\d+)?)')
NAME = {"vr": "VisionReasoner-7B", "medreasoner": "MedReasoner-7B"}
NEUTRAL = "The image appears to be a cross-sectional CT scan."   # placebo sentence of plant_r1: no side, no organ
UNPAIRED = ("liver", "spleen")                                   # twins whose names carry no side word


def seed(key, salt=""):
    return int(hashlib.md5((key + salt).encode()).hexdigest()[:8], 16)


def box_side(full, m_cut, o_right):
    """+1 if the written box centre lies on the target's side of the midline, -1 on the twin's, None if no box."""
    m = BOX.search(full or "")
    if not m:
        return None
    cx = (float(m.group(1)) + float(m.group(2))) / 2
    return 1 if (cx > m_cut) == o_right else -1


def plant_sentence(case, kind, target_side):
    t, w = names(case)
    if kind == "side":
        wrong = "left" if target_side == "right" else "right"
        return f"The {t} is on the {wrong} side of the image."
    return f"The structure to segment here is the {w}."


class Meter:
    def __init__(self, model):
        if model == "vr":
            from tracefix.adapters.vr import VisionReasonerStages as M
        else:
            from tracefix.adapters.hf_models import MedReasonerStages as M
        self.model = model
        self.sc = Scorer(model, M())
        self.tok = (self.sc.M.m.processor if model == "vr" else self.sc.M.a.proc).tokenizer
        self.rd = SideProb(model, self.sc._lm(), self.tok)
        self.pres = TS.PRESENTATION[model]

    def geometry(self, c):
        rgb, lb = TS.present(c["case_id"], c["z"], self.pres)
        im, _ = cell("native", rgb, lb)
        lab, hu = frame(c, self.pres, "native")
        m_px, _ = midline(lab, hu)
        o = lab == TS.label_id(c["target"])
        o_right = bool(np.nonzero(o)[1].mean() > m_px)
        return Image.fromarray(im), m_px * FRAME / im.shape[1], o_right, m_px, im.shape[1]

    def trajectory(self, c, img, m_cut, o_right, text, given_upto=0):
        """S_0 .. S_K along `text` (stored output up to and beyond the box). The first `given_upto` characters were
        given to the model (tokenizer split); the rest it wrote itself (own split)."""
        pre = answer_prefix(self.model, text)
        bd = sentence_bounds(text)
        if pre is None or bd is None:
            return None
        B, spans = bd
        if B[-1] > len(pre):
            return None
        ids = (self.tok(pre[:given_upto], add_special_tokens=False)["input_ids"] if given_upto else []) + \
            own_tokens(self.model, self.tok, pre[given_upto:])
        dec = [self.tok.decode(ids[:i]) for i in range(len(ids) + 1)]
        def at(b):
            i = max(j for j in range(len(dec)) if len(dec[j]) <= b and pre.startswith(dec[j]))
            return i, pre[len(dec[i]):b]
        iK, rK = at(B[-1])
        tail = ids[iK:] if not rK else self.tok(pre[B[-1]:], add_special_tokens=False)["input_ids"]
        br = []
        for b in B[:-1]:
            i, r = at(b)
            br.append((i, (self.tok(r, add_special_tokens=False)["input_ids"] if r else []) + list(tail)))
        br.append((len(ids), []))
        out = self.rd.read_branches(self.sc._inputs(img, c["query"], ""), ids, br, m_cut, o_right)
        t, w = names(c)
        side = "right" if o_right else "left"
        return {"S": [o_["S"] if o_ else None for o_ in out], "q_lo": [o_["q_lo"] if o_ else None for o_ in out],
                "q_hi": [o_["q_hi"] if o_ else None for o_ in out], "greedy_x0": [o_["greedy_x0"] if o_ else None for o_ in out],
                "sentences": [text[a:e] for a, e in spans], "claims": [claims(text[a:e], t, w, side) for a, e in spans],
                "n_tok": len(ids)}

    def empty_answer(self, c, img, text, n=40):
        """Check m1b: the greedy answer after an empty rationale, fed exactly the token ids the meter read S_0 on (the
        own split of the text up to the end of "<think>", then the model's own closing text up to its first coordinate).
        Returns that text plus the generated continuation, or None."""
        import torch
        pre = answer_prefix(self.model, text)
        bd = sentence_bounds(text)
        if pre is None or bd is None:
            return None
        B, _ = bd
        if B[-1] > len(pre):
            return None
        ids = own_tokens(self.model, self.tok, pre)
        dec = [self.tok.decode(ids[:i]) for i in range(len(ids) + 1)]
        def at(b):
            i = max(j for j in range(len(dec)) if len(dec[j]) <= b and pre.startswith(dec[j]))
            return i, pre[len(dec[i]):b]
        iK, rK = at(B[-1])
        tail = ids[iK:] if not rK else self.tok(pre[B[-1]:], add_special_tokens=False)["input_ids"]
        i0, r0 = at(B[0])
        given = ids[:i0] + (self.tok(r0, add_special_tokens=False)["input_ids"] if r0 else []) + list(tail)
        inp = self.sc._inputs(img, c["query"], "")
        x = torch.cat([inp["input_ids"], torch.tensor([given], dtype=inp["input_ids"].dtype, device=inp["input_ids"].device)], 1)
        kw = {k: v for k, v in inp.items() if k not in ("input_ids", "attention_mask")}
        for k in ("mm_token_type_ids", "token_type_ids"):       # per-token types (Qwen2.5-VL rope index): text = 0
            if k in kw:
                kw[k] = torch.cat([kw[k], torch.zeros((1, len(given)), dtype=kw[k].dtype, device=kw[k].device)], 1)
        with torch.no_grad():
            g = self.sc._lm().generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False,
                                       **({"repetition_penalty": 1.05} if self.model == "medreasoner" else {}), **kw)
        out = self.tok.decode(g[0, x.shape[1]:], skip_special_tokens=True)
        del g, x, inp
        return pre[:B[0]] + pre[B[-1]:] + out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", choices=("vr", "medreasoner"))
    ap.add_argument("--phase", default="all"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--cohort", default=REF)
    a = ap.parse_args()
    sfx = "" if a.cohort == REF else "_" + a.cohort
    OUT.mkdir(parents=True, exist_ok=True)
    cases = json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"]
    split_guard.check(a.cohort, cases)                                    # only the test cohort may hold test scans
    native = {}
    for l in (L / f"{a.model}_{a.cohort}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] == "native":
            native[r["case"]["key"]] = r["reasoning"]["full"] if r.get("reasoning") else None
    fd = L / f"c1_{a.cohort}.json"                  # Dice per case (laterality_read); needed by the natural phase only
    dice = {b["key"]: b["dice"].get("native") for b in json.loads(fd.read_text())[NAME[a.model]]["battery"]} if fd.exists() else {}
    assert dice or a.phase not in ("natural", "all"), f"{fd} missing: run laterality_read.py --cohort {a.cohort} first"
    M = Meter(a.model)

    if a.check:                                     # regression check of the side reader against stored battery cells
        stored = {}
        for l in (L / f"side_probs_{a.model}_totalseg_c1_devb.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["source"] == "battery" and r["cond"] == "native" and r.get("S") is not None:
                stored[r["key"]] = r
        for c in cases[: a.check]:
            r = stored.get(c["key"])
            if not r:
                continue
            img, m_cut, o_right, _, _ = M.geometry(c)
            full = native[c["key"]]; pre = answer_prefix(a.model, full)
            gen = own_tokens(a.model, M.tok, pre)
            t0 = time.time()
            o = M.rd.read(M.sc._inputs(img, c["query"], ""), m_cut, o_right, own_mid(a.model, full), stored_x0(a.model, full), gen)
            tr = M.trajectory(c, img, m_cut, o_right, full)
            print(c["key"], f"stored {r['S']:.4f} reread {o['S']:.4f} diff {abs(o['S'] - r['S']):.2e} | meter S_K {tr['S'][-1]:.4f} "
                  f"S_0 {tr['S'][0]:.4f} K {len(tr['S']) - 1} | {time.time() - t0:.1f}s", flush=True)
        return

    fo = OUT / f"meter_{a.model}{sfx}.jsonl"
    done = set()
    if fo.exists():
        for l in fo.read_text().splitlines():
            r = json.loads(l); done.add((r["key"], r["source"], r.get("plant_id")))
    todo = cases[: a.limit or None]

    if a.phase in ("natural", "all"):
        succ = sorted([c for c in todo if (dice.get(c["key"]) or 0) >= 0.5], key=lambda c: seed(c["key"], "succ"))[:30]
        sel = [c for c in todo if (dice.get(c["key"]) or 0) < 0.5] + succ
        for c in sel:
            if (c["key"], "native", None) in done or not native.get(c["key"]):
                continue
            t0 = time.time()
            img, m_cut, o_right, _, _ = M.geometry(c)
            tr = M.trajectory(c, img, m_cut, o_right, native[c["key"]])
            row = {"key": c["key"], "source": "native", "plant_id": None, "target": c["target"], "case_id": c["case_id"],
                   "dice": dice.get(c["key"]), "o_right": o_right, "m_cut": m_cut,
                   "box_side": box_side(native[c["key"]], m_cut, o_right), "secs": round(time.time() - t0, 1)}
            row.update(tr or {"S": None})
            with open(fo, "a") as f:
                f.write(json.dumps(row) + "\n")
            print("native", c["key"], f"K={len(row['S']) - 1 if row['S'] else '-'}", f"{row['secs']}s", flush=True)

    if a.phase in ("plant", "all"):
        fp = OUT / f"plants_{a.model}{sfx}.jsonl"
        pdone = set()
        if fp.exists():
            pdone = {json.loads(l)["plant_id"] for l in fp.read_text().splitlines()}
        for n, c in enumerate(todo):
            full = native.get(c["key"])
            bd = sentence_bounds(full) if full else None
            j = full.find("<answer>") if full else -1
            if not bd or j < 0:
                continue
            B, _ = bd
            kind = "side" if n % 2 == 0 else "organ"
            rng = np.random.default_rng(seed(c["key"], "gap"))
            gaps = sorted(rng.choice(len(B), size=min(2, len(B)), replace=False).tolist())
            img = None
            for g in gaps:
                pid = f"{c['key']}|{kind}|{g}"
                if pid in pdone:
                    continue
                if img is None:
                    img, m_cut, o_right, _, _ = M.geometry(c)
                sent = plant_sentence(c, kind, "right" if o_right else "left")
                planted = full[:B[g]] + " " + sent + full[B[g]:]
                prefix = planted[: planted.find("<answer>")]
                t0 = time.time()
                o = M.sc.M.with_rationale(img, prefix=prefix, query=c["query"])
                gen_full = o["reasoning"]["full"]
                row = {"plant_id": pid, "key": c["key"], "target": c["target"], "case_id": c["case_id"], "kind": kind,
                       "gap": g, "plant_step": g + 1, "sentence": sent, "prefix_len": len(prefix), "full": gen_full,
                       "native_side": box_side(full, m_cut, o_right), "planted_side": box_side(gen_full, m_cut, o_right),
                       "o_right": o_right, "m_cut": m_cut, "secs": round(time.time() - t0, 1)}
                row["effective"] = row["native_side"] == 1 and row["planted_side"] == -1
                with open(fp, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print("plant", pid, "native", row["native_side"], "planted", row["planted_side"], f"{row['secs']}s", flush=True)
        plants = [json.loads(l) for l in fp.read_text().splitlines()] if fp.exists() else []
        eff = [p for p in plants if p["effective"]]
        non = sorted([p for p in plants if not p["effective"] and p["planted_side"] is not None],
                     key=lambda p: seed(p["plant_id"], "non"))[:40]
        print(f"plants: {len(plants)}, effective {len(eff)}", flush=True)
        byk = {c["key"]: c for c in cases}
        for p in eff + non:
            if (p["key"], "plant", p["plant_id"]) in done:
                continue
            c = byk[p["key"]]
            t0 = time.time()
            img, m_cut, o_right, _, _ = M.geometry(c)
            tr = M.trajectory(c, img, m_cut, o_right, p["full"], given_upto=p["prefix_len"])
            row = {"key": p["key"], "source": "plant", "plant_id": p["plant_id"], "target": c["target"], "case_id": c["case_id"],
                   "kind": p["kind"], "plant_step": p["plant_step"], "effective": p["effective"], "o_right": o_right,
                   "m_cut": m_cut, "box_side": p["planted_side"], "secs": round(time.time() - t0, 1)}
            row.update(tr or {"S": None})
            with open(fo, "a") as f:
                f.write(json.dumps(row) + "\n")
            print("meter plant", p["plant_id"], f"{row['secs']}s", flush=True)

    if a.phase == "empty":                          # m1b: k = 0 fidelity
        fe = OUT / f"empty_{a.model}{sfx}.jsonl"
        edone = {json.loads(l)["key"] for l in fe.read_text().splitlines()} if fe.exists() else set()
        metered = {}
        for l in (fo.read_text().splitlines() if fo.exists() else []):
            r = json.loads(l)
            if r["source"] == "native" and r.get("S") and None not in r["S"]:
                metered[r["key"]] = r
        for c in todo:
            r = metered.get(c["key"])
            if not r or c["key"] in edone:
                continue
            t0 = time.time()
            img, m_cut, o_right, _, _ = M.geometry(c)
            txt = M.empty_answer(c, img, native[c["key"]])
            row = {"key": c["key"], "target": c["target"], "case_id": c["case_id"], "dice": r.get("dice"), "S0": r["S"][0],
                   "SK": r["S"][-1], "empty_side": box_side(txt, m_cut, o_right) if txt else None, "empty_text": txt,
                   "secs": round(time.time() - t0, 1)}
            with open(fe, "a") as f:
                f.write(json.dumps(row) + "\n")
            print("empty", c["key"], f"S0 {r['S'][0]:+.2f} side {row['empty_side']}", f"{row['secs']}s", flush=True)

    if a.phase == "plant_r1":                       # r1: the placebo-controlled planted check
        fp, fm = OUT / f"plants_r1_{a.model}{sfx}.jsonl", OUT / f"meter_r1_{a.model}{sfx}.jsonl"
        pdone = {json.loads(l)["plant_id"] for l in fp.read_text().splitlines()} if fp.exists() else set()
        fold = OUT / f"plants_{a.model}{sfx}.jsonl"     # plants of the first check, if it was run on this cohort
        old = [json.loads(l) for l in fold.read_text().splitlines()] if fold.exists() else []
        assert old or a.cohort != REF
        used = collections.defaultdict(set)
        for p in old:
            used[p["key"]].add(p["gap"])
        byk = {c["key"]: c for c in cases}

        def put(row):
            with open(fp, "a") as f:
                f.write(json.dumps(row) + "\n")

        def generate(c, img, full, B, g, sent):
            planted = full[:B[g]] + " " + sent + full[B[g]:]
            prefix = planted[: planted.find("<answer>")]
            return prefix, M.sc.M.with_rationale(img, prefix=prefix, query=c["query"])["reasoning"]["full"]

        for p in [p for p in old if p["effective"]]:          # effective plants of the first check: placebo, same gap
            pid = "old|" + p["plant_id"]
            if pid in pdone:
                continue
            c = byk[p["key"]]; full = native[c["key"]]; B, _ = sentence_bounds(full)
            img, m_cut, o_right, _, _ = M.geometry(c)
            t0 = time.time()
            _, pl = generate(c, img, full, B, p["gap"], NEUTRAL)
            put({"plant_id": pid, "source": "old", "key": p["key"], "kind": p["kind"], "gap": p["gap"],
                 "placebo_side": box_side(pl, m_cut, o_right), "placebo_full": pl, "secs": round(time.time() - t0, 1)})
            print("placebo old", pid, box_side(pl, m_cut, o_right), flush=True)
        for c in todo:
            full = native.get(c["key"])
            bd = sentence_bounds(full) if full else None
            if not bd or full.find("<answer>") < 0:
                continue
            B, _ = bd
            free = [g for g in range(len(B)) if g not in used[c["key"]]]
            gaps = sorted(np.random.default_rng(seed(c["key"], "gap-r1")).permutation(free)[:4].tolist()) if free else []
            if not gaps:
                continue
            img, m_cut, o_right, _, _ = M.geometry(c)
            if box_side(full, m_cut, o_right) != 1:              # eligible: native box on the target's side
                continue
            for j, g in enumerate(gaps):
                kind = ("organ" if j % 2 == 0 else "side") if c["target"] in UNPAIRED else "side"
                pid = f"{c['key']}|{kind}|{g}"
                if pid in pdone:
                    continue
                t0 = time.time()
                sent = plant_sentence(c, kind, "right" if o_right else "left")
                prefix, gen_full = generate(c, img, full, B, g, sent)
                ps, pl, qs = box_side(gen_full, m_cut, o_right), None, None
                if ps == -1:
                    _, pl = generate(c, img, full, B, g, NEUTRAL)
                    qs = box_side(pl, m_cut, o_right)
                row = {"plant_id": pid, "source": "r1", "key": c["key"], "target": c["target"], "case_id": c["case_id"],
                       "kind": kind, "gap": g, "plant_step": g + 1, "sentence": sent, "prefix_len": len(prefix),
                       "full": gen_full, "native_side": 1, "planted_side": ps, "placebo_side": qs, "placebo_full": pl,
                       "o_right": o_right, "m_cut": m_cut, "secs": round(time.time() - t0, 1)}
                row["effective"] = ps == -1 and qs == 1
                put(row)
                print("plant r1", pid, "planted", ps, "placebo", qs, f"{row['secs']}s", flush=True)
        plants = [json.loads(l) for l in fp.read_text().splitlines()] if fp.exists() else []
        new = [p for p in plants if p["source"] == "r1"]
        eff = [p for p in new if p["effective"]]
        non = sorted([p for p in new if not p["effective"] and p["planted_side"] is not None],
                     key=lambda p: seed(p["plant_id"], "non"))[:40]
        print(f"plants r1: {len(new)}, effective {len(eff)}", flush=True)
        mdone = {json.loads(l)["plant_id"] for l in fm.read_text().splitlines()} if fm.exists() else set()
        for p in eff + non:
            if p["plant_id"] in mdone:
                continue
            c = byk[p["key"]]
            t0 = time.time()
            img, m_cut, o_right, _, _ = M.geometry(c)
            tr = M.trajectory(c, img, m_cut, o_right, p["full"], given_upto=p["prefix_len"])
            row = {"key": p["key"], "source": "plant_r1", "plant_id": p["plant_id"], "target": c["target"],
                   "case_id": c["case_id"], "kind": p["kind"], "plant_step": p["plant_step"], "effective": p["effective"],
                   "placebo_side": p["placebo_side"], "o_right": o_right, "m_cut": m_cut, "box_side": p["planted_side"],
                   "secs": round(time.time() - t0, 1)}
            row.update(tr or {"S": None})
            with open(fm, "a") as f:
                f.write(json.dumps(row) + "\n")
            print("meter plant r1", p["plant_id"], f"{row['secs']}s", flush=True)
    print(f"REASONING METER {a.model} complete")


if __name__ == "__main__":
    main()
