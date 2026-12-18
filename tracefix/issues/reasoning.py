"""Reasoning check: the pointing meter, the claim checker and the decisive-sentence diagnosis.

pointing meter   S_k = the side probability (`sideprob`) read after the rationale up to the end of sentence k,
                 followed by the model's own closing text; k = 0 (no reasoning) to K (the whole rationale).
                 S_k > 0 favours the target's side, S_k < 0 the twin's; dS_k = S_k - S_(k-1)
claim checker    per sentence: a wrong image side for the target, or the twin identified as the structure
diagnosis        verdicts of `diagnose`, with sigma the model's noise level from the placebo conditions:
                   side correct                  S_K >= 0
                   reasoning-caused              (the paper's "caused by sentence k*") S_K < 0, k* = argmin dS_k,
                                                 dS_k* < -sigma and S_K - dS_k* > 0 (without the move of sentence k*
                                                 the side would be the target's); the claim of sentence k* is
                                                 reported as R2 wrong side, R1 wrong organ or unchecked
                   decided before the reasoning  otherwise, if S_0 < 0 (the twin was preferred before any sentence)
                   drifted                       otherwise (S_K < 0 with no single decisive sentence)
"""
import re
from tracefix.issues.claims import V2

SENT_END = re.compile(r"[.!?](?=\s|$)")


def sentence_bounds(full):
    """(boundaries, spans) in `full`'s character offsets: boundaries[0] = just after "<think>", boundaries[k] = end of
    sentence k; spans[k-1] = (start, end) of sentence k. None without a <think> ... </think> part."""
    s, e = full.find("<think>"), full.find("</think>")
    if s < 0 or e < 0 or e < s:
        return None
    a = s + len("<think>")
    body = full[a:e]
    spans, prev = [], 0
    for m in SENT_END.finditer(body):
        seg = body[prev:m.end()]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            spans.append((a + prev + lead, a + m.end()))
        prev = m.end()
    rest = body[prev:]
    if rest.strip():
        lead = len(rest) - len(rest.lstrip())
        spans.append((a + prev + lead, a + prev + len(rest.rstrip())))
    return [a] + [en for _, en in spans], spans


def names(case):
    """(target name, twin name) as the queries word them, without the article."""
    strip = lambda q: re.sub(r"^(the|this)\s+", "", q.strip(), flags=re.I)
    return strip(case["query"]), strip(case["twin_query"])


GENERIC = re.compile(r"\b(?:requested|target|queried|asked)\s+(?:organ|structure|kidney|lobe|region)\b", re.I)


def claims(sentence, target, twin, target_side):
    """Checkable claims of one sentence. target_side: 'left' / 'right', the target's true image side in this cell.
    Returns {'side': 'correct' | 'wrong' | None, 'organ': 'wrong' | None}."""
    low = sentence.lower()
    has_t = target.lower() in low or bool(GENERIC.search(sentence))
    has_w = twin.lower() in low
    side = None
    found = {next(g for g in m.groups() if g).lower() for m in V2.finditer(sentence)}
    if has_t and not has_w and len(found) == 1:
        side = "correct" if found.pop() == target_side else "wrong"
    ident = re.compile(r"\b(?:is|appears\s+to\s+be|corresponds\s+to|identified\s+as|represents)\s+(?:the\s+)?"
                       + re.escape(twin.lower()) + r"\b")
    organ = "wrong" if ident.search(low) else None
    return {"side": side, "organ": organ}


def diagnose(S, cl, sigma):
    """S: [S_0 .. S_K]; cl: claims per sentence (K entries); sigma: the model's placebo noise level."""
    K = len(S) - 1
    if S[-1] >= 0:
        return {"verdict": "side correct"}
    d = [S[k] - S[k - 1] for k in range(1, K + 1)]
    if d:
        k = min(range(K), key=lambda j: d[j])
        if d[k] < -sigma and S[-1] - d[k] > 0:
            c = cl[k]
            kind = "R2 wrong side" if c["side"] == "wrong" else ("R1 wrong organ" if c["organ"] == "wrong" else "unchecked")
            return {"verdict": "reasoning-caused", "step": k + 1, "claim": kind, "move": d[k]}
    return {"verdict": "decided before the reasoning" if S[0] < 0 else "drifted"}


def first_wrong(cl):
    """Baseline: the first sentence carrying a wrong claim (1-based), None if none."""
    return next((i + 1 for i, c in enumerate(cl) if c["side"] == "wrong" or c["organ"] == "wrong"), None)
