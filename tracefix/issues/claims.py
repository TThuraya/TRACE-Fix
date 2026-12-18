"""Image-side claims in a rationale: the side of the image that the model's text names ("on the left side of the
image"). Used to compare what a rationale states with the half its mask lands on, and to find the claims that the
own-rationale edits swap (tools/rationale_edit.py).

v1 (the reader of `tools/survey_claims.py`) only reads "<side> side/half/part/... of the image", "the image's <side>"
and "on the <side> of/in the image". A hand-labelled sample of the design split (seed 2026, 40 VisionReasoner + 40
MedReasoner rationales) found v1 precise (20 / 22 detected claims correct) but missing quadrant and corner wording
("the upper left quadrant of the image", "near the bottom left of the image", "center-left of the image"): recall
11 / 18 for VisionReasoner. v2 adds those forms; it was checked on a second, fresh sample of the design split.
Both return 'left' / 'right' when every image-side phrase agrees, 'both' when they disagree, None when none.
"""
import re

_IMG = r"(?:image|scan|picture|slice|figure)"
V1 = re.compile(
    r"\b(left|right)(?:[- ]hand)?(?:[- ]most)?\s+(?:side|half|part|portion|aspect|region)\s+of\s+the\s+" + _IMG +
    r"|\b(?:image|scan|picture|slice)(?:'s|’s)\s+(left|right)\b"
    r"|\bon\s+the\s+(left|right)\s+(?:of|in)\s+the\s+(?:image|scan|picture|slice)", re.I)
V2 = re.compile(
    r"\b(?:(?:upper|lower|top|bottom|central|center|centre|middle|far)[- ]+)?(left|right)(?:[- ]hand)?(?:[- ]most)?"
    r"(?:[- ]+(?:upper|lower|central))?\s*(?:side|half|part|portion|aspect|region|quadrant|corner|area|edge)?\s+"
    r"(?:(?:part|portion|side|half)\s+)?of\s+the\s+" + _IMG +
    r"|\b(?:image|scan|picture|slice)(?:'s|’s)\s+(?:(?:upper|lower|top|bottom)\s+)?(left|right)\b"
    r"|\b(?:on|in|at|to(?:wards?)?)\s+the\s+(left|right)\s+(?:of|in)\s+the\s+" + _IMG, re.I)


def _claim(rx, text):
    s = {next(g for g in m.groups() if g).lower() for m in rx.finditer(text or "")}
    return s.pop() if len(s) == 1 else ("both" if s else None)


def image_side_claim_v1(text):
    return _claim(V1, text)


def image_side_claim(text):
    """v2, the default reader."""
    return _claim(V2, text)
