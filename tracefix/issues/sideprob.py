"""Geometry-free side probability: from a box model's own next-token distribution after its own text, the
probability that the centre of the box it would write lies on the target o's side of the spine midline rather than
the twin's, and the side preference S read from it. No candidate answer is drawn, so the readout cannot depend on
how well a fixed candidate matches the model's drawing style (the reason the fixed-candidate score of sidepref.py
did not pass its checks for VisionReasoner and MedReasoner).

  prefix   the model's own stored text for the condition, up to the first character of the box's first coordinate
           (its own answer opener, no template; e.g. '</think>\\n<answer>[{"bbox_2d": ['), replayed as it was produced:
           the prompt and any given text in one pass, the text the model wrote token by token in its own split
           (own_tokens)
  q        P(centre (x0 + x1) / 2 on o's side of the midline m)
           = sum_v P(x0 = v) * P(x1 beyond 2m - v | x0 = v, y0 = own)            (box order is x0, y0, x1, y1)
  S        log q - log(1 - q)   (q clipped to [1e-9, 1 - 1e-9])

x0: digit-by-digit enumeration on the KV cache (every digit is one token in all three tokenisers, checked); a node is
expanded while its probability is >= TAU_X0 (a node below it keeps its mass at the midpoint of the longest values it
can still reach, `Grammar.mid`). The centre is >= x0, so an x0 right of the midline puts the centre right of it
whatever x1 is: those values need no walk. Of the x0 mass at or left of the midline (if >= AMB_MIN of the total), up
to MAX_TOP values spread over it get the x1 walk (the value holding each mass quantile (k + 1/2) / MAX_TOP, plus the
most probable); for the others the walked fraction is interpolated linearly in x0. The walked values are spread over
the mass because a model can spread x0 over many neighbouring integers (VisionReasoner does). q_lo / q_hi bound q
assuming the fraction does not fall as x0 grows (a larger x0 lowers the cut); mono_drop, the largest fall between
walked values, checks that assumption.
y0 is the model's own written y0 with its separators, reused for every x0 value (vertical, it does not decide the
side; greedy decoding if absent). x1: a node is expanded only while its reachable values straddle the cut 2m - v, so
the split of its mass is exact (down to MIN_EXPAND, below which a straddling node goes by its midpoint).
Probabilities are those of the decoding that produced the stored outputs: MedReasoner's was run with
repetition_penalty=1.05, applied here as transformers applies it (checked identical to
RepetitionPenaltyLogitsProcessor).
Tokens other than digits, '.' and the ',' terminator are malformed: their mass is recorded and dropped.
Coordinates are read in the model's own frame: 840 x 840 (VisionReasoner, MedReasoner), 0-1 (MedGemma).
"""
import math, re
import numpy as np

BOX_RE = re.compile(r'"bbox(?:_2d)?"\s*:\s*\[\s*')
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
TAU_X0, MAX_TOP, AMB_MIN, MIN_EXPAND = 0.01, 16, 1e-3, 1e-4
FRAME = 840
# repetition penalty of the decoding that produced the stored outputs (backbones/box_models.py and
# tracefix.adapters.hf_models pass repetition_penalty=1.05 for MedReasoner; VisionReasoner and MedGemma decode without
# one). The readout applies it exactly as transformers' RepetitionPenaltyLogitsProcessor does, over every token id in
# the sequence so far.
PENALTY = {"medreasoner": 1.05}


def answer_prefix(model, full):
    """Own text up to the first character of the box's first coordinate; None when there is no box."""
    full = full or ""
    st = 0
    if model != "medgemma":
        st = full.find("</think>")
        if st < 0:
            return None
    m = BOX_RE.search(full, st)
    return None if m is None else full[: m.end()]


MID_RE = re.compile(r"\s*,\s*\d+(?:\.\d+)?\s*,\s*")


def own_mid(model, full):
    """The model's own text between its x0 and x1 (separator, y0, separator), e.g. ', 0.4, ' or ',360,'."""
    pre = answer_prefix(model, full)
    if pre is None:
        return None
    s = full[len(pre):]
    m0 = NUM_RE.match(s)
    m1 = MID_RE.match(s, m0.end()) if m0 else None
    return m1.group(0) if m1 else None


def stored_x0(model, full):
    pre = answer_prefix(model, full)
    if pre is None:
        return None
    m = NUM_RE.match(full[len(pre):])
    return m.group(0) if m else None


# The models' own token split of tags whose tokenizer split differs (found by regenerating stored outputs and comparing
# the generated ids with the tokenizer's split of the same text): VisionReasoner writes "<think>" as
# "<", "think", ">" where the tokenizer gives "<th", "ink", ">". Everything else matched the tokenizer's split.
OWN_SPLIT = {"vr": {"<think>": ("<", "think", ">")}}


def own_tokens(model, tok, text):
    """Token ids of text the model wrote itself, split as the model splits it."""
    tags = OWN_SPLIT.get(model, {})
    if not tags:
        return tok(text, add_special_tokens=False)["input_ids"] if text else []
    pat = re.compile("(" + "|".join(re.escape(t) for t in tags) + ")")
    ids = []
    for part in pat.split(text):
        if part in tags:
            for piece in tags[part]:
                pi = tok(piece, add_special_tokens=False)["input_ids"]
                assert len(pi) == 1, (piece, pi)
                ids += pi
        elif part:
            ids += tok(part, add_special_tokens=False)["input_ids"]
    return ids


class Grammar:
    """Numbers as the models write them: integers of up to 3 digits (840 frame) or d.dd (0-1 frame)."""

    def __init__(self, decimal):
        self.decimal = decimal

    def can_extend(self, p, ch):
        if self.decimal:
            if ch == ".":
                return len(p) == 1
            return len(p) == 0 or ("." in p and len(p.split(".")[1]) < 2)
        return ch != "." and len(p) < 3

    def complete(self, p):
        return bool(p) and not p.endswith(".")

    def at_limit(self, p):
        return (len(p.split(".")[1]) == 2) if (self.decimal and "." in p) else (not self.decimal and len(p) == 3)

    def intervals(self, p):
        """Closed intervals of the values reachable from prefix p."""
        if self.decimal:
            if "." not in p:
                a = int(p)
                return [(a, a + 0.99)]
            ip, dp = p.split(".")
            lo = float(ip + "." + dp) if dp else float(ip)
            return [(lo, lo + (10 ** -len(dp) if dp else 1) - 0.01)]
        a = int(p)
        return [(a * 10 ** j, a * 10 ** j + 10 ** j - 1) for j in range(0, 3 - len(p) + 1)]

    def side(self, p, t):
        """+1 if every reachable value is > t, -1 if every one is <= t, None if they straddle t."""
        iv = self.intervals(p)
        if all(lo > t for lo, _ in iv):
            return 1
        if all(hi <= t for _, hi in iv):
            return -1
        return None

    def mid(self, p):
        lo, hi = self.intervals(p)[-1]
        return (lo + hi) / 2


class SideProb:
    """Reads q and S for one condition. `lm` is the language model, `tok` its tokenizer, `inputs` the processor
    output for (image, prompt, own prefix)."""

    def __init__(self, model, lm, tok):
        import torch
        self.torch, self.lm, self.model, self.tok = torch, lm, model, tok
        self.g = Grammar(decimal=(model == "medgemma"))
        self.pen = PENALTY.get(model)
        chars = "0123456789." if self.g.decimal else "0123456789"
        self.char = {}
        for ch in chars:
            ids = tok(ch, add_special_tokens=False)["input_ids"]
            assert len(ids) == 1, (ch, ids)
            self.char[ch] = ids[0]
        self.comma = tok(",", add_special_tokens=False)["input_ids"]
        assert len(self.comma) == 1
        vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
        dec = [tok.convert_tokens_to_string([v]) if v is not None else "" for v in vocab]
        self.term = np.array([i for i, s in enumerate(dec) if s.startswith(",")])
        self.term_set = set(self.term.tolist())
        self.digit_ids = set(self.char[c] for c in "0123456789")
        self.char_ids = set(self.char.values())
        self.is_sep = np.array([s.strip() == "," for s in dec])                 # ',' or ', ' between numbers
        self.is_space = np.array([s != "" and s.strip() == "" for s in dec])

    # ------------------------------------------------------------------ cache helpers
    def _probs(self, lg):
        """Next-token probabilities from float32 logits, with the stored decoding's repetition penalty if it had one."""
        if self.pen:
            ids = self.torch.cat([self.seen, self.torch.tensor(self.path, dtype=self.seen.dtype, device=lg.device)])
            sc = lg[ids]
            lg = lg.clone()
            lg[ids] = self.torch.where(sc < 0, sc * self.pen, sc / self.pen)
        return lg.log_softmax(-1).cpu().double().exp().numpy()

    def _fwd(self, ids):
        t = self.torch.tensor([ids], device=self.dev)
        o = self.lm(input_ids=t, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self.pos += len(ids); self.nfwd += 1
        self.path.extend(ids)
        return self._probs(o.logits[0, -1].float())

    def _rewind(self, n):
        self.pos = n
        del self.path[n - self.base:]
        self.cache.crop(n)

    # ------------------------------------------------------------------ x0: value enumeration
    def _values(self, probs, p, mass, vals, rest, greedy):
        greedy[p] = int(np.argmax(probs))
        pt = float(probs[self.term].sum())
        if self.g.complete(p):
            vals[p] = vals.get(p, 0.0) + mass * pt
        else:
            self.bad += mass * pt
        used = pt
        for ch, tid in self.char.items():
            pc = float(probs[tid]); used += pc; m = mass * pc
            if m < 1e-12:
                continue
            q = p + ch
            if not self.g.can_extend(p, ch):
                self.bad += m; continue
            if self.g.at_limit(q):
                vals[q] = vals.get(q, 0.0) + m; continue
            if m >= TAU_X0:
                here = self.pos
                sub = self._fwd([tid])
                self._values(sub, q, m, vals, rest, greedy)
                self._rewind(here)
            else:
                rest.append((q, m))
        self.bad += mass * max(0.0, 1.0 - used)

    def _greedy_value(self, greedy):
        p = ""
        while p in greedy:
            a = greedy[p]
            ch = next((c for c, i in self.char.items() if i == a), None)
            if ch is None or not self.g.can_extend(p, ch):
                return p if a in self.term_set else p + "?"
            p += ch
            if self.g.at_limit(p):
                return p
        return p + "?"                                           # left the expanded part of the tree

    # ------------------------------------------------------------------ x1: threshold walk
    def _beyond(self, probs, p, t, mass):
        """(mass of values > t, mass <= t), conditional on reaching prefix p; malformed mass goes to self.bad."""
        hi = lo = 0.0
        pt = float(probs[self.term].sum())
        if self.g.complete(p):
            if float(p) > t:
                hi += pt
            else:
                lo += pt
        else:
            self.bad += mass * pt
        used = pt
        for ch, tid in self.char.items():
            pc = float(probs[tid]); used += pc
            if pc * mass < 1e-12:
                continue
            q = p + ch
            if not self.g.can_extend(p, ch):
                self.bad += mass * pc; continue
            s = self.g.side(q, t)
            if s is None and pc * mass < MIN_EXPAND:
                s = 1 if self.g.mid(q) > t else -1
            if s is not None:
                if s > 0:
                    hi += pc
                else:
                    lo += pc
                continue
            here = self.pos
            sub = self._fwd([tid])
            h, l = self._beyond(sub, q, t, mass * pc)
            self._rewind(here)
            hi += pc * h; lo += pc * l
        self.bad += mass * max(0.0, 1.0 - used)
        return hi, lo

    def _to_x1(self, v):
        """Force x0 = v and its ',' then decode greedily through y0; returns the next-token distribution at the first
        digit of x1, or None if the model leaves the box format."""
        probs = self._fwd([self.char[c] for c in v] + self.comma)
        commas = 1
        for _ in range(12):
            a = int(np.argmax(probs))
            if commas == 2 and a in self.digit_ids:
                return probs
            if self.is_sep[a]:
                commas += 1
                if commas > 2:
                    return None
            elif not (a in self.char_ids or self.is_space[a]):
                return None
            probs = self._fwd([a])
        return None

    # ------------------------------------------------------------------ the readout
    def read(self, inputs, m_cut, o_right, mid=None, stored=None, gen=None):
        """m_cut: midline in the model's coordinate frame; o_right: o lies on the image's right of the midline;
        mid: the model's own text between x0 and x1 (own_mid), reused as y0 for every x0 value; None: greedy y0.
        stored: the x0 the model wrote (for the fidelity check f1: its probability against the greedy value's).
        gen: ids of the text the model wrote itself before its box (own_tokens); `inputs` then hold only the prompt and
        any text it was given. They are fed one at a time, as it wrote them, so the decoding state is the one that
        produced the stored output (a one-pass prefill of the same ids differs by bf16 rounding, enough to flip a
        near-tie)."""
        torch = self.torch
        self.dev = inputs["input_ids"].device
        self.bad, self.nfwd = 0.0, 0
        gen = list(gen or [])
        self.seen = torch.cat([inputs["input_ids"][0].detach().to(self.dev),
                               torch.tensor(gen, dtype=inputs["input_ids"].dtype, device=self.dev)])
        with torch.no_grad():
            o = self.lm(**inputs, use_cache=True, logits_to_keep=1)
            self.cache = o.past_key_values
            lg = o.logits[0, -1]
            for t in gen:                                        # replay of the model's own tokens
                o = self.lm(input_ids=torch.tensor([[t]], device=self.dev), past_key_values=self.cache, use_cache=True,
                            logits_to_keep=1)
                lg = o.logits[0, -1]
            base = inputs["input_ids"].shape[1] + len(gen)
            res = self._readout(lg, base, m_cut, o_right, mid, stored)
            del self.cache
        return res

    def read_branches(self, inputs, gen, branches, m_cut, o_right):
        """Pointing meter (reasoning check): one pass over the replayed text `gen` (token by token, as in `read`) with
        a read at each branch. branches: [(i, extra_ids)] with i non-decreasing; at each, `extra_ids` (e.g. the model's
        closing text) are fed after gen[:i], q / S are read with greedy y0, and the cache is cropped back to gen[:i]."""
        torch = self.torch
        self.dev = inputs["input_ids"].device
        gen = list(gen)
        prompt = inputs["input_ids"][0].detach().to(self.dev)
        out = []
        with torch.no_grad():
            o = self.lm(**inputs, use_cache=True, logits_to_keep=1)
            self.cache = o.past_key_values
            lg = o.logits[0, -1]
            P, done = inputs["input_ids"].shape[1], 0
            for i, extra in branches:
                assert i >= done
                while done < i:
                    o = self.lm(input_ids=torch.tensor([[gen[done]]], device=self.dev), past_key_values=self.cache,
                                use_cache=True, logits_to_keep=1)
                    lg = o.logits[0, -1]; done += 1
                here, lb = P + done, lg
                for t in extra:
                    o = self.lm(input_ids=torch.tensor([[t]], device=self.dev), past_key_values=self.cache, use_cache=True,
                                logits_to_keep=1)
                    lb = o.logits[0, -1]
                self.bad, self.nfwd = 0.0, 0
                self.seen = torch.cat([prompt, torch.tensor(gen[:done] + list(extra), dtype=prompt.dtype, device=self.dev)])
                out.append(self._readout(lb, here + len(extra), m_cut, o_right, None, None))
                self.cache.crop(here)
            del self.cache
        return out

    def _readout(self, lg, base, m_cut, o_right, mid, stored):
        """q and S from the logits `lg` at the box's first coordinate; the cache holds the prefix (length `base`)."""
        with self.torch.no_grad():
            self.pos = self.base = base
            self.path = []
            probs = self._probs(lg.float())
            vals, rest, greedy = {}, [], {}
            self._values(probs, "", 1.0, vals, rest, greedy)
            gx0 = self._greedy_value(greedy)
            ent = [(float(v), mv, v) for v, mv in vals.items()] + [(self.g.mid(p), mv, None) for p, mv in rest]
            tot = sum(mv for _, mv, _ in ent)
            if tot <= 0:
                return None
            # The centre (x0 + x1) / 2 is >= x0, so an x0 right of the midline puts the centre right of it whatever x1
            # is (x1 < x0 is not a box). Only x0 values at or left of the midline need the x1 walk.
            on_right = sum(mv for x, mv, _ in ent if x > m_cut)
            amb = sorted([e for e in ent if e[0] <= m_cut])                     # by position
            amb_tot = sum(mv for _, mv, _ in amb)
            walk, valued = set(), [i for i, e in enumerate(amb) if e[2] is not None]
            if amb_tot >= AMB_MIN * tot and valued:
                # walk points spread over the ambiguous x0 mass: the value holding each quantile (k + 1/2) / MAX_TOP
                # (the enumerated value nearest to it; at equal distance, the most probable spelling), plus the most
                # probable value
                cum, k = 0.0, 0
                for i, (x, mv, v) in enumerate(amb):
                    cum += mv
                    while k < MAX_TOP and cum >= (k + 0.5) / MAX_TOP * amb_tot:
                        walk.add(min(valued, key=lambda j: (abs(amb[j][0] - x), -amb[j][1]))); k += 1
                walk.add(max(valued, key=lambda j: amb[j][1]))
            per = []                                             # (x, mass, v, fraction of the centre right)
            for i in sorted(walk):
                x, mv, v = amb[i]
                self._rewind(base)
                p1 = self._fwd([self.char[c] for c in v] + self.tok(mid, add_special_tokens=False)["input_ids"]) \
                    if mid else self._to_x1(v)
                if p1 is None:                                   # left the format: x0's own side (left)
                    per.append((x, mv, v, 0.0)); continue
                hi, lo = self._beyond(p1, "", 2 * m_cut - x, mv)
                per.append((x, mv, v, hi / max(hi + lo, 1e-300)))
            self._rewind(base)
        # not walked: fraction interpolated linearly in x0 between the walked neighbours (flat beyond them). Bounds
        # assume the fraction does not fall as x0 grows (a larger x0 lowers the cut 2m - x0): between neighbours it
        # lies between their fractions, below the first walked value in [0, f], above the last in [f, 1]; without any
        # walk, [0, 1]. mono_drop: the largest fall between consecutive walked values (checks that assumption).
        xs = [e[0] for e in per]; fs = [e[3] for e in per]
        r_walk = sum(mv * f for _, mv, _, f in per)
        r_est = r_lo = r_hi = 0.0
        approx = 0.0
        for i, (x, mv, v) in enumerate(amb):
            if i in walk:
                continue
            approx += mv
            if not per:
                est, lo_f, hi_f = 0.0, 0.0, 1.0
            elif x <= xs[0]:
                est, lo_f, hi_f = fs[0], 0.0, fs[0]
            elif x >= xs[-1]:
                est, lo_f, hi_f = fs[-1], fs[-1], 1.0
            else:
                j = int(np.searchsorted(xs, x)); xa, xb, fa, fb = xs[j - 1], xs[j], fs[j - 1], fs[j]
                est = fa + (fb - fa) * (x - xa) / (xb - xa) if xb > xa else fa
                lo_f, hi_f = min(fa, fb), max(fa, fb)
            r_est += mv * est; r_lo += mv * lo_f; r_hi += mv * hi_f
        mono_drop = max([0.0] + [fs[i] - fs[i + 1] for i in range(len(fs) - 1)])
        base_r = on_right + r_walk
        right, rlo, rhi = base_r + r_est, base_r + r_lo, base_r + r_hi
        on_o = right if o_right else tot - right
        lo_, hi_ = (rlo, rhi) if o_right else (tot - rhi, tot - rlo)
        q = min(max(on_o / tot, 1e-9), 1 - 1e-9)
        return {"S": math.log(q) - math.log(1 - q), "q": q, "amb": amb_tot / tot, "cover": (1 - approx / amb_tot) if amb_tot else 1.0,
                "approx": approx / tot, "mono_drop": mono_drop, "q_lo": lo_ / tot, "q_hi": hi_ / tot,
                "bad": self.bad, "nfwd": self.nfwd, "greedy_x0": gx0,
                "p_stored": vals.get(stored), "p_greedy": vals.get(gx0),
                "x0_top": [(v, round(mv, 6)) for v, mv in sorted(vals.items(), key=lambda t: -t[1])[:5]],
                "top": [(v, round(mv, 6), round(f, 6)) for _, mv, v, f in per]}
