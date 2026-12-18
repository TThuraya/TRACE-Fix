#!/usr/bin/env python3
"""The LLM judge, a diagnosis baseline: a multimodal LLM names the failing stage and the issue of a case.

Calls an external API (OpenAI chat completions); no GPU. The judge sees what a user of the model sees and names the
first stage that failed and the issue, chosen from TRACE-Fix's list of issues in plain words, the decisive sentence
where it blames the reasoning, a one-line explanation and a confidence, as JSON (structured output with a fixed
schema; temperature 0 where the model accepts it, otherwise the model's default, which is logged).

  input    the CT slice exactly as the model received it (its presentation), enlarged by an integer factor to about
           512 px, with the model's mask outlined in yellow and its box drawn in cyan (box models); the request, a
           one-line description of the model, the display convention, the model's stages in order and the issues
           offered; the model's written output, with the sentences of its rationale numbered (VisionReasoner,
           MedReasoner; numbering by `tracefix.issues.reasoning.sentence_bounds`, the split Edit the sentence uses)
  variant  'labelled' (with reference masks) adds the reference outline in green and says that the output failed;
           'labelfree' (without reference masks) has no outline: the judge first decides whether the output is
           correct and may answer 'no_failure'
  sets     planted                 the planted faults that took effect (results/planted/cause_<model>.jsonl; the
                                   stage is known by construction)
           planted:f5box           the box faults (F5) of the three box models again, drawn with the box that their
                                   decoder received (both planted sets: labelled variant only)
           natural:<cohort>        the failures of the stage walk on the design split (totalseg_c1_devb) or the
                                   validation split (totalseg_c1_deva)
           Only cases of the design and validation splits are sent: a case of any other split stops the script, so
           no case of the test split is ever sent to the external service.
  answer   only the issues that apply to the model are offered (no reasoning stage without a written rationale, no
           mask stage without a box, as in the stage rule). The answer is parsed as JSON; not JSON, or an issue that
           was not offered, is recorded as a parse error; a stage that does not match the issue is flagged; an
           invalid sentence number falls back to sentence 1. The issue is mapped to TRACE-Fix's issue string and,
           through the table of matched repairs (`loop_run.matched_arm`), to the repair it calls for: the judge's
           repair in test H5 (tools/h5_judge.py)
  read     planted sets: stage accuracy on effective faults (family level) with a host-bootstrap CI, per fault and
           macro over faults (for the box models also with the box faults' answers taken from planted:f5box);
           natural sets: agreement with TRACE-Fix's stage and issue group, and the number of failures where the
           judge's repair differs from TRACE-Fix's. Parse errors are counted and left out.

Usage
  llm_judge.py build <set> [--variant labelled|labelfree] [--models m,..]       images + one example prompt; no API
  llm_judge.py run <set> --judge <model id> --price-in <USD/1M> --price-out <USD/1M> [--variant ..] [--models ..]
               [--budget 25] [--limit N]      OPENAI_API_KEY from the environment, never printed or logged;
               resumable; stops before the spend logged by all judge runs in the output directory would pass
               --budget (USD)
  llm_judge.py read                           -> <out>/judge_read.{json,md}
  --out DIR (default results/judge); --mock (run only): answers derived from TRACE-Fix's own record, no API, for
  testing the read-out and H5 code paths (judge id 'mock'; never mixed into results/judge).
"""
import argparse, base64, collections, datetime, hashlib, io, json, os, pathlib, re, sys, time
import urllib.error, urllib.request
import numpy as np
from PIL import Image, ImageDraw
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix.issues.reasoning import sentence_bounds

MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
NAME = dict(MODELS)
REF = "totalseg_c1_devb"
COHORTS = (REF, "totalseg_c1_deva")                     # design and validation splits; the test split is never read
WRITES, BOXES = ("vr", "medreasoner"), ("medgemma", "vr", "medreasoner")
API = "https://api.openai.com/v1/chat/completions"
EXPECT = {"F2": "perception", "F4": "reasoning", "F5-miss": "localisation", "F5-extent": "localisation", "F6": "mask"}
YELLOW, CYAN, GREEN = (255, 230, 0), (0, 220, 255), (40, 255, 40)
OUT = P3 / "results/judge"

# id: (stage, the plain words the judge reads, TRACE-Fix's issue string -> the table of matched repairs)
ISSUES = {
    "not_seen": ("perception", "the model did not take in the requested structure from the image at all (it does not "
                 "seem to see it), so no later stage could find it", "not encoded at the model's input"),
    "decisive_sentence": ("reasoning", "one sentence of the written reasoning sent the model to the wrong side or the "
                          "wrong structure, and the output follows it (give that sentence's number)", "decisive sentence"),
    "reasoning_drifted": ("reasoning", "the written reasoning drifted to the wrong side or the wrong structure without "
                          "one decisive sentence", "drifted (no single sentence)"),
    "side_word_mapped_wrong": ("localisation", "wrong side: the output is on the mirror-image twin (the same organ on "
                               "the patient's other side) because the model maps the side word ('left' / 'right') to the "
                               "wrong side of the image", "laterality: side word mapped to the wrong image side"),
    "fixed_image_side": ("localisation", "wrong side: the output is on the twin because the model marks the same side "
                         "of the image whatever side is requested", "laterality: fixed image side"),
    "twin_by_appearance": ("localisation", "wrong side: the output is on the twin because the twin looks more like what "
                           "the model expects the requested structure to look like", "laterality: twin preferred by appearance"),
    "wrong_place": ("localisation", "wrong place: the output is on another structure, or on tissue that is neither the "
                    "requested structure nor its twin", "wrong place"),
    "too_large": ("localisation", "wrong size: the output is on the requested structure but much too large",
                  "wrong size: too large"),
    "too_small": ("localisation", "wrong size: the output is on the requested structure but much too small",
                  "wrong size: too small"),
    "mask_from_right_box": ("mask", "the box is right (on the requested structure, about the right size) but the mask "
                            "drawn from it is wrong", "M1 prompt-limited"),
}
GROUP_OF = {"not_seen": "perception", "decisive_sentence": "reasoning", "reasoning_drifted": "reasoning",
            "side_word_mapped_wrong": "wrong side", "fixed_image_side": "wrong side", "twin_by_appearance": "wrong side",
            "wrong_place": "wrong place", "too_large": "wrong size", "too_small": "wrong size",
            "mask_from_right_box": "mask", "no_failure": "no failure"}
ABOUT = {"medgemma": "a medical vision-language model that answers with a box around the structure; a separate "
                     "segmenter then draws the mask from that box. It writes no reasoning.",
         "lens": "a segmentation model that outputs a mask directly. It outputs no box and writes no reasoning.",
         "vr": "a vision-language model that first writes its reasoning, then answers with a box (and a point); a "
               "separate segmenter then draws the mask from that box.",
         "medreasoner": "a medical vision-language model that first writes its reasoning, then answers with a box (and "
                        "points); a separate segmenter then draws the mask from that box."}
SYSTEM = ("You audit a medical image segmentation model on one case. You see what its user sees: the CT image as the "
          "model received it, the request, the model's output drawn on the image and the text the model wrote. Name "
          "the stage that failed first and the issue, choosing only from the list given, and answer in JSON.")


def sname(s):
    return s.replace(":", "-")


def allowed(model, variant="labelled"):
    ids = [i for i, (st, _, _) in ISSUES.items() if (st != "reasoning" or model in WRITES) and (st != "mask" or model in BOXES)]
    return ids + (["no_failure"] if variant == "labelfree" else [])


def schema(model, variant):
    ids = allowed(model, variant)
    stages = [s for s in ("perception", "reasoning", "localisation", "mask") if any(ISSUES[i][0] == s for i in ids if i in ISSUES)]
    stages += ["none"] if variant == "labelfree" else []
    return {"name": "diagnosis", "strict": True, "schema": {
        "type": "object", "additionalProperties": False,
        "required": ["stage", "issue", "sentence", "explanation", "confidence"],
        "properties": {"stage": {"type": "string", "enum": stages}, "issue": {"type": "string", "enum": ids},
                       "sentence": {"type": ["integer", "null"]}, "explanation": {"type": "string"},
                       "confidence": {"type": "number"}}}}


# ---------------------------------------------------------------------------------------------------------- cases
def cases(setname, model):
    """yield (key, case, native record, truth, load); load() -> (rgb as the model saw it, reference mask, model's mask)."""
    if setname in ("planted", "planted:f5box"):
        # planted:f5box: the box faults of the box models again, drawn with the box their decoder received.
        # The planted records store the box the model emitted; F5 mirrors or enlarges it before the decoder
        # (tracefix.faults.action), so the plain planted set showed the judge the emitted box beside a mask drawn from
        # the faulted one. The same transform, the same image size and, for VisionReasoner, the same int() as there.
        f5box = setname == "planted:f5box"
        if f5box:
            from tracefix.faults import transform_box
        recs = {}
        for l in (P3 / f"results/planted/{model}.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["condition"] == "native":
                recs[r["case"]["key"]] = r
        for row in map(json.loads, (P3 / f"results/planted/cause_{model}.jsonl").read_text().splitlines()):
            if f5box and not (row["fault"] in ("F5-miss", "F5-extent") and model in BOXES):
                continue
            rec = recs[row["key"]]; c = rec["case"]
            if c.get("split") != "dev_b":
                raise SystemExit(f"{row['key']}: split {c.get('split')!r} is not dev_b; stopping")
            mpath = P3 / f"results/planted/masks/{model}/{row['key']}.npz"
            if f5box:
                h, w = np.load(mpath)["native"].shape[:2]
                kind = row["fault"].split("-")[1]
                bx = [transform_box(b, w, h, kind) for b in boxes_of(rec, model)]
                bx = [list(map(int, b)) for b in bx] if model == "vr" else bx
                rec = {**rec, "localisation": {**(rec.get("localisation") or {}), "boxes": bx,
                                               "boxes_emitted": boxes_of(rec, model)}}
            def load(c=c, mpath=mpath):                                          # the planted runs' input (planted.py)
                return (*TS.render(c["case_id"], c["z"], c["target"]), np.load(mpath)["native"])
            yield row["key"], c, rec, {"fault": row["fault"], "host_key": row["host_key"]}, load
        return
    kind, cohort = setname.split(":", 1)
    if kind != "natural" or cohort not in COHORTS:
        raise SystemExit(f"set {setname!r}: only planted, planted:f5box, natural:{COHORTS[0]}, natural:{COHORTS[1]}")
    stage = "results/stage/stage_c1.json" if cohort == REF else f"results/stage/stage_c1_{cohort}.json"
    S = json.loads((P3 / stage).read_text())[NAME[model]]["cases"]
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{cohort}.json").read_text())["cases"]}
    recs = {}
    for l in (P3 / f"results/laterality/{model}_{cohort}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] == "native":
            recs[r["case"]["key"]] = r
    pres = TS.PRESENTATION[model]
    for f in S:
        c = coh[f["key"]]
        if c.get("split") not in ("dev_a", "dev_b"):
            raise SystemExit(f"{f['key']}: split {c.get('split')!r} is not dev_a / dev_b; stopping")
        def load(c=c):
            rgb, lab = TS.present(c["case_id"], c["z"], pres)
            return rgb, lab == TS.label_id(c["target"]), np.load(P3 / f"results/laterality/masks/{model}/{c['key']}.npz")["native"]
        yield f["key"], c, recs[f["key"]], {"stage": f["stage"], "part": f["part"], "issue": f["issue"],
                                            "dice": f.get("dice")}, load


# ------------------------------------------------------------------------------------------------ what the judge sees
def edge(m):
    p = np.pad(m.astype(bool), 1)
    inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    e = p[1:-1, 1:-1] & ~inner
    q = np.pad(e, 1)
    return e | q[:-2, 1:-1] | q[1:-1, :-2]                                   # 2 px line


def render(rgb, mask, boxes, gt=None):
    H, W = rgb.shape[:2]
    s = max(1, round(512 / max(H, W)))                                       # integer upscale to about 512 px
    up = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W * s, H * s), Image.NEAREST)) > 0
    a = np.asarray(Image.fromarray(rgb).resize((W * s, H * s), Image.BICUBIC)).copy()
    if gt is not None:
        a[edge(up(gt))] = GREEN
    a[edge(up(mask))] = YELLOW
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    for b in boxes:
        d.rectangle([b[0] * s, b[1] * s, b[2] * s, b[3] * s], outline=CYAN, width=2)
    return im


def boxes_of(rec, model):
    return [list(map(float, b)) for b in ((rec.get("localisation") or {}).get("boxes") or [])] if model in BOXES else []


def text_block(model, rec):
    full = ((rec.get("reasoning") or {}).get("full") or "").strip()
    if model in WRITES:
        sb = sentence_bounds(full)
        if sb and sb[1]:
            sp = sb[1]
            ans = full[full.find("</think>") + len("</think>"):].strip()
            return ("The model's reasoning, sentences numbered:\n"
                    + "\n".join(f"[{i}] {full[a:e].strip()}" for i, (a, e) in enumerate(sp, 1))
                    + f"\nThe model's answer: {ans[:600] or '(none)'}"), len(sp)
        return "The model's text output (it has no separate reasoning part):\n" + (full[:2000] or "(none)"), 0
    note = " (the mask is not drawn from this text)" if model == "lens" else ""
    return f"The model's text output{note}:\n" + (full[:600] or "(none)"), 0


def stage_lines(model):
    L = ["Perception: the model takes in the image."]
    if model in WRITES:
        L.append("Reasoning: the model writes its reasoning, which decides where it will look.")
    L.append("Localisation: the model decides where the requested structure is "
             + ("(its box)." if model in BOXES else "(its mask; this model outputs no box)."))
    if model in BOXES:
        L.append("Mask: the segmenter draws the mask from the box.")
    return [f"{i}. {x}" for i, x in enumerate(L, 1)]


def prompt(model, c, variant, text):
    lab = variant == "labelled"
    drawn = ["the model's mask outlined in yellow"] + (["its box in cyan"] if model in BOXES else []) + \
            (["the expert outline of the requested structure in green (the correct answer)"] if lab else [])
    L = [f"The model: {ABOUT[model]}",
         f"Request: segment {c['query']}.",
         "Image: one axial CT slice, exactly as the model received it, in the standard radiological convention (the "
         "patient's left side is on the image's right; the patient's front is at the top).",
         "Drawn on the image: " + "; ".join(drawn) + ".",
         "The output is wrong: it overlaps the expert outline too little (Dice below 0.5)." if lab else
         "First decide whether the output is correct. If it is, answer stage 'none' and issue 'no_failure'.",
         "",
         "The model works in stages, in this order. A later stage cannot undo an earlier stage's mistake, so name the "
         "FIRST stage that went wrong:"] + stage_lines(model) + \
        ["", "Issues (pick exactly one; its stage is in brackets):"] + \
        [f"- {i} ({ISSUES[i][0]}): {ISSUES[i][1]}" for i in allowed(model, variant) if i in ISSUES] + \
        (["- no_failure (none): the output is correct."] if not lab else []) + \
        ["", text, "",
         "Answer in JSON: stage, issue, sentence (the number of the decisive sentence for issue decisive_sentence, "
         "otherwise null), explanation (one line: why this stage and this issue), confidence (0 to 1)."]
    return "\n".join(L)


def png_of(setname, model, key, variant, rec, load):
    d = OUT / "inputs" / sname(setname) / model
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{key}__{variant}.png"
    if not f.exists():
        rgb, gt, mk = load()
        render(rgb, mk, boxes_of(rec, model), gt if variant == "labelled" else None).save(f)
    return f.read_bytes()


# -------------------------------------------------------------------------------------------------------- answers
def tf_issue(iss, k):
    if iss == "decisive_sentence":
        return f"decisive sentence (sentence {k})"
    return ISSUES[iss][2] if iss in ISSUES else None


def parse(content, model, variant, nsent):
    try:
        o = json.loads(content)
    except Exception:
        return {"error": "not JSON"}
    iss, st = o.get("issue"), o.get("stage")
    if iss not in allowed(model, variant):
        return {**o, "error": "issue not offered"}
    o["stage_consistent"] = st == (ISSUES[iss][0] if iss in ISSUES else "none")
    k = None
    if iss == "decisive_sentence":
        k = o.get("sentence")
        if not isinstance(k, int) or not 1 <= k <= max(nsent, 1):
            o["sentence_invalid"], k = True, 1                                # fixed fallback: sentence 1
    from loop_run import matched_arm
    ti = tf_issue(iss, k)
    o.update({"k": k, "tf_issue": ti, "group": GROUP_OF[iss], "arm": matched_arm(model, ti) if ti else None})
    return o


def scrub(msg):
    return re.sub(r"sk-[A-Za-z0-9_\-\*]{4,}", "sk-[redacted]", msg)          # API errors may quote part of the key


def call(body, secret, timeout=180):
    data = json.dumps(body).encode()
    for attempt in range(6):
        req = urllib.request.Request(API, data=data, headers={"Authorization": "Bearer " + secret,
                                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read()), None
        except urllib.error.HTTPError as e:
            msg = scrub(e.read().decode(errors="replace")[:600])
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(5 * 2 ** attempt)
                continue
            return None, (e.code, msg)
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5:
                time.sleep(5 * 2 ** attempt)
                continue
            return None, (0, scrub(str(e)))
    return None, (0, "retries exhausted")


def spent():
    tot = 0.0
    for f in OUT.glob("*__*.jsonl"):
        tot += sum(json.loads(l).get("usd") or 0 for l in f.read_text().splitlines())
    return tot


def mock_answer(model, variant, truth, nsent, rng):
    """Test only: TRACE-Fix's own call, perturbed for a third of the cases."""
    inv = {v[2]: k for k, v in ISSUES.items()}
    if "fault" in truth:
        want = EXPECT[truth["fault"]]
        iss = next(i for i in allowed(model) if ISSUES[i][0] == want) if any(ISSUES[i][0] == want for i in allowed(model)) else "wrong_place"
    else:
        t = truth["issue"]
        iss = "decisive_sentence" if t.startswith("decisive") else inv.get(t, "wrong_place")
        if iss not in allowed(model, variant):
            iss = "wrong_place"
    if rng.random() < 1 / 3:
        iss = str(rng.choice(allowed(model, variant)))
    k = int(rng.integers(1, max(nsent, 1) + 1)) if iss == "decisive_sentence" else None
    return json.dumps({"stage": ISSUES[iss][0] if iss in ISSUES else "none", "issue": iss, "sentence": k,
                       "explanation": "mock", "confidence": 0.5})


def run(a):
    mock = a.mock
    if mock:
        a.judge, a.price_in, a.price_out = "mock", 0.0, 0.0
        if OUT == P3 / "results/judge":
            raise SystemExit("--mock writes only outside results/judge: pass --out <scratch dir>")
    else:
        secret = os.environ.get("OPENAI_API_KEY")
        if not secret:
            raise SystemExit("OPENAI_API_KEY is not set in this environment")
        if a.price_in is None or a.price_out is None:
            raise SystemExit("--price-in and --price-out (USD per 1M tokens) are required for the budget")
    rng = np.random.default_rng(0)
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", a.judge)
    temp_ok, est = True, 0.05
    for model in a.models:
        fo = OUT / f"{sname(a.set)}_{model}_{a.variant}__{slug}.jsonl"
        done = {json.loads(l)["key"] for l in fo.read_text().splitlines()} if fo.exists() else set()
        n = 0
        for key, c, rec, truth, load in cases(a.set, model):
            if key in done:
                continue
            if a.limit and n >= a.limit:
                break
            if not mock and spent() + est > a.budget:
                print(f"budget: spend {spent():.2f} + next ~{est:.3f} would pass US${a.budget}; stopping", flush=True)
                return
            img = b"" if mock else png_of(a.set, model, key, a.variant, rec, load)
            text, nsent = text_block(model, rec)
            user = prompt(model, c, a.variant, text)
            t0 = time.time()
            if mock:
                content, resp, usage, temp = mock_answer(model, a.variant, truth, nsent, rng), {"model": "mock"}, {}, None
            else:
                body = {"model": a.judge, "seed": 0, "max_completion_tokens": 4000,
                        "response_format": {"type": "json_schema", "json_schema": schema(model, a.variant)},
                        "messages": [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": [
                                         {"type": "text", "text": user},
                                         {"type": "image_url", "image_url": {
                                             "url": "data:image/png;base64," + base64.b64encode(img).decode(),
                                             "detail": "high"}}]}]}
                if temp_ok:
                    body["temperature"] = 0
                resp, err = call(body, secret)
                if err and err[0] == 400 and "temperature" in err[1] and temp_ok:
                    temp_ok = False                                          # the model's default temperature is used
                    print("the model accepts no temperature 0: its default is used and logged", flush=True)
                    body.pop("temperature")
                    resp, err = call(body, secret)
                if err:
                    raise SystemExit(f"API error {err[0]}: {err[1]}")
                content = resp["choices"][0]["message"].get("content") or ""
                usage, temp = resp.get("usage") or {}, (0 if temp_ok else "model default")
            usd = (usage.get("prompt_tokens", 0) * a.price_in + usage.get("completion_tokens", 0) * a.price_out) / 1e6
            est = max(est, usd * 1.5)
            row = {"key": key, "set": a.set, "model": model, "variant": a.variant, "truth": truth, "nsent": nsent,
                   "answer": parse(content, model, a.variant, nsent), "raw": content,
                   "judge_requested": a.judge, "judge_model": resp.get("model"), "temperature": temp,
                   "date": datetime.datetime.now().isoformat(timespec="seconds"), "usage": usage, "usd": round(usd, 6),
                   "image_sha256": hashlib.sha256(img).hexdigest(), "system": SYSTEM, "prompt": user,
                   "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason"), "secs": round(time.time() - t0, 2)}
            with open(fo, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            n += 1
            ans = row["answer"]
            print(model, key, ans.get("issue"), ans.get("k"), ans.get("arm"), f"${usd:.4f}", flush=True)
    print(f"JUDGE RUN {a.set} {a.variant} {a.judge} complete; logged spend US${spent():.2f}", flush=True)


def build(a):
    n = collections.Counter()
    ex = {}
    for model in a.models:
        for i, (key, c, rec, truth, load) in enumerate(cases(a.set, model)):
            if a.limit and i >= a.limit:
                break
            png_of(a.set, model, key, a.variant, rec, load)
            text, nsent = text_block(model, rec)
            ex.setdefault(model, (key, SYSTEM + "\n\n---\n\n" + prompt(model, c, a.variant, text)))
            n[model] += 1
    d = OUT / "prompts"
    d.mkdir(parents=True, exist_ok=True)
    for model, (key, txt) in ex.items():
        (d / f"{sname(a.set)}_{model}_{a.variant}.txt").write_text(f"# example: {key}\n\n{txt}\n")
    print(f"{a.set} {a.variant}: {dict(n)} = {sum(n.values())} calls; images in {OUT / 'inputs' / sname(a.set)}")


# -------------------------------------------------------------------------------------------------------- read-out
def boot(hits, groups, n=2000, seed=0):
    if not hits:
        return None
    by = collections.defaultdict(list)
    for h, g in zip(hits, groups):
        by[g].append(h)
    keys, rng = list(by), np.random.default_rng(seed)
    st = [np.mean([x for k in rng.choice(keys, len(keys)) for x in by[k]]) for _ in range(n)]
    return [round(float(np.percentile(st, 2.5)), 3), round(float(np.percentile(st, 97.5)), 3)]


def pstats(ok):
    """Planted: stage accuracy on effective faults (family level), host-bootstrap CI, per fault, macro, named as."""
    hits = [int(ISSUES.get(r["answer"]["issue"], ("none",))[0] == EXPECT[r["truth"]["fault"]]) for r in ok]
    per = collections.defaultdict(list)
    for r, h in zip(ok, hits):
        per[r["truth"]["fault"]].append(h)
    return {"stage_acc": round(float(np.mean(hits)), 3) if hits else None,
            "stage_ci": boot(hits, [r["truth"]["host_key"] for r in ok]),
            "by_fault": {k: [int(sum(v)), len(v)] for k, v in sorted(per.items())},
            "macro": round(float(np.mean([np.mean(v) for v in per.values()])), 3) if per else None,
            "named_as": {k: dict(collections.Counter(ISSUES.get(r["answer"]["issue"], ("none",))[0] for r in ok
                                                     if r["truth"]["fault"] == k)) for k in per}}


def read(a):
    from loop_run import matched_arm
    from diag_baselines import GROUP
    kstar = lambda s: int(re.search(r"sentence (\d+)", s).group(1)) if re.search(r"sentence (\d+)", s) else 1
    res, md = {}, ["# A1a LLM judge vs TRACE-Fix\n"]
    bf = P3 / "results/stage/baselines_devb.json"                           # TRACE-Fix and output-only, same plants
    B = json.loads(bf.read_text()) if bf.exists() else {}
    files = sorted(OUT.glob("*__*.jsonl"))
    if not files:
        print("no judge runs yet"); return
    for f in files:
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        if not rows:
            continue
        s, model, variant, judge = rows[0]["set"], rows[0]["model"], rows[0]["variant"], rows[0]["judge_requested"]
        ok = [r for r in rows if "error" not in r["answer"]]
        o = {"n": len(rows), "parse_errors": len(rows) - len(ok), "usd": round(sum(r["usd"] or 0 for r in rows), 3),
             "judge_model": sorted({r["judge_model"] for r in rows if r["judge_model"]}),
             "temperature": sorted({str(r["temperature"]) for r in rows}),
             "sentence_invalid": sum(bool(r["answer"].get("sentence_invalid")) for r in ok),
             "stage_inconsistent": sum(not r["answer"].get("stage_consistent", True) for r in ok)}
        if s in ("planted", "planted:f5box"):
            o.update(pstats(ok))
            fx = OUT / f.name.replace("planted_", "planted-f5box_", 1)            # the box faults re-judged
            if s == "planted" and model in BOXES and fx.exists():
                fixed = {r["key"]: r for r in map(json.loads, fx.read_text().splitlines())}
                box = [r for r in rows if r["truth"]["fault"] in ("F5-miss", "F5-extent")]
                if all(r["key"] in fixed for r in box):
                    corr = [fixed[r["key"]] if r in box else r for r in rows]
                    okc = [r for r in corr if "error" not in r["answer"]]
                    oc = {**o, "n": len(corr), "parse_errors": len(corr) - len(okc),
                          "usd": round(sum(r["usd"] or 0 for r in corr), 3), **pstats(okc)}
                    res.setdefault(judge, {}).setdefault(f"planted, box faults with the decoder's box | "
                                                         f"{variant}", {})[NAME[model]] = oc
        else:
            st = [r for r in ok if r["answer"]["issue"] != "no_failure"]
            o["noticed"] = len(st)
            o["stage_agree"] = sum(ISSUES[r["answer"]["issue"]][0] == r["truth"]["stage"] for r in st)
            o["group_agree"] = sum(r["answer"]["group"] == GROUP.get(r["truth"]["part"], r["truth"]["part"]) for r in st)
            diff = 0
            for r in st:
                m = matched_arm(model, r["truth"]["issue"])
                b = r["answer"]["arm"]
                same = m == b and (m != "rs" or kstar(r["truth"]["issue"]) == r["answer"]["k"])
                diff += not same
            o["repair_differs"] = diff
            o["confusion"] = dict(collections.Counter(f"{GROUP.get(r['truth']['part'], r['truth']['part'])} -> {r['answer']['group']}"
                                                      for r in ok).most_common(8))
        res.setdefault(judge, {}).setdefault(f"{s} | {variant}", {})[NAME[model]] = o
    for judge, sets in res.items():
        md.append(f"## judge `{judge}`\n")
        for sv, per in sets.items():
            md.append(f"### {sv}\n")
            if sv.startswith("planted:f5box"):
                md += ["The box faults of the box models only, drawn with the box their decoder received.\n",
                       "| model | plants | judge: stage accuracy [host CI] | judge by fault (hit/n) | judge named as | "
                       "TRACE-Fix by fault | output-only by fault | US$ |", "|---|---|---|---|---|---|---|---|"]
                for nm, o in per.items():
                    bf_ = ((B.get("planted") or {}).get(nm) or {}).get("faults") or {}
                    tf = {k: bf_.get(k, {}).get("tf_cause_acc") for k in o["by_fault"]}
                    oo = {k: bf_.get(k, {}).get("oo_acc") for k in o["by_fault"]}
                    md.append(f"| {nm} | {o['n']} | {o['stage_acc']} {o['stage_ci']} | {o['by_fault']} | {o['named_as']} | "
                              f"{tf} | {oo} | {o['usd']} |")
            elif sv.startswith("planted"):
                md += ["| model | effective plants | judge: stage accuracy [host CI] | judge: macro over faults | "
                       "TRACE-Fix: macro | output-only: macro | judge by fault (hit/n) | US$ |",
                       "|---|---|---|---|---|---|---|---|"]
                for nm, o in per.items():
                    b = (B.get("planted") or {}).get(nm) or {}
                    md.append(f"| {nm} | {o['n']} | {o['stage_acc']} {o['stage_ci']} | {o['macro']} | "
                              f"{b.get('macro_tf_cause')} | {b.get('macro_oo')} | {o['by_fault']} | {o['usd']} |")
            else:
                md += ["| model | failures | noticed | judge: stage agrees | judge: issue group agrees | output-only: stage "
                       "/ group agrees (dev_b) | repair differs (H5 set) | parse errors | US$ |",
                       "|---|---|---|---|---|---|---|---|---|"]
                for nm, o in per.items():
                    b = (B.get("natural") or {}).get(nm) if sv.startswith(f"natural:{REF}") else None
                    oo = f"{b['stage_agree']} / {b['group_agree']}" if b else "–"
                    md.append(f"| {nm} | {o['n']} | {o['noticed']} | {o['stage_agree']} | {o['group_agree']} | {oo} | "
                              f"{o['repair_differs']} | {o['parse_errors']} | {o['usd']} |")
            md.append("")
    (OUT / "judge_read.json").write_text(json.dumps(res, indent=1))
    (OUT / "judge_read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "run", "read"))
    ap.add_argument("set", nargs="?", default="")
    ap.add_argument("--variant", choices=("labelled", "labelfree"), default="labelled")
    ap.add_argument("--models", default=",".join(NAME))
    ap.add_argument("--judge"); ap.add_argument("--price-in", type=float); ap.add_argument("--price-out", type=float)
    ap.add_argument("--budget", type=float, default=25.0); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=""); ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    a.models = [m for m in a.models.split(",") if m]
    if a.out:
        OUT = pathlib.Path(a.out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "read":
        return read(a)
    if a.set.startswith("planted") and a.variant != "labelled":
        raise SystemExit("the planted set is judged with the labelled variant only")
    if a.cmd == "build":
        return build(a)
    if not a.mock and not a.judge:
        raise SystemExit("--judge <model id> is required")
    run(a)


if __name__ == "__main__":
    main()
