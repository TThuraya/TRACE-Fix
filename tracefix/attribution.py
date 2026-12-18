"""Per-case stage attribution from the survey's tests: native, oracle-rationale and true-box Dice, plus the image-side
claim of the rationale. Used to score the planted faults (tools/planted_score.py).

The true-box swap carries the target's identity AND its extent, so it repairs reasoning and localisation failures
alike. It is evidence about the DECODER only (the mask stage is adequate when the true box works), not about which
upstream stage failed: naming localisation whenever the true box repairs sends almost every failure of the
development survey there. The rule therefore separates the upstream stages by evidence that carries ground truth,
tested in this order:
  perception    when the perception check is available: the target cannot be read from the visual tokens
                (tools/perception_probe.py); without it (perception_ok=None) a perception failure is counted under
                localisation:miss, which then reads "perception or localisation"
  reasoning     the rationale makes a checkable claim (image side) that is wrong, and the mask follows the claim
                (lands on the claimed side) or the oracle rationale repairs beyond replay noise (Dice rises by more
                than delta and reaches FAIL); or no checkable claim, and the oracle rationale repairs beyond
                replay noise
  localisation  otherwise, when the true box repairs (Dice(gt_box) >= TAU_MASK); split by what the mask did:
                MISS (wrong place) or EXTENT (right place, wrong size; survey_identity outcome over / under)
  mask          the true box does not repair (Dice(gt_box) < TAU_MASK)
  unattributed  no true-box result; never forced into a stage
A mixed claim (both sides stated) never names reasoning. When the two reasoning tests disagree (a wrong claim that
the mask does not follow and the oracle does not repair, or a right claim with an oracle repair), the case is
flagged inconsistent.
"""
FAIL, TAU_MASK = 0.5, 0.5
EXTENT = {"over", "under"}


def attribute(native, gt_box, oracle=None, delta=0.0, claim=None, claim_side=None, mask_side=None, outcome=None,
              perception_ok=None, interventional=False):
    """One failing case. native, gt_box, oracle: Dice. claim: 'right' | 'wrong' | 'mixed' | 'none' | None (no rationale
    or no checkable side). claim_side / mask_side: image half ('left' | 'right' | None). outcome: survey_identity's
    reading of the native mask. perception_ok: the perception check's verdict, or None when it was not run.
    interventional: the stricter variant, the more accurate one on the planted faults: reasoning needs the oracle
    repair; a wrong claim alone (even one the mask follows) only marks the case inconsistent. Without it, a
    localisation fault that moves the mask to a wrongly claimed side is named reasoning.
    Returns (stage, inconsistent) or (None, False) for a case that did not fail."""
    if native >= FAIL:
        return None, False
    if perception_ok is False:
        return "perception", False
    oracle_fix = oracle is not None and oracle - native > delta and oracle >= FAIL
    follows = claim == "wrong" and claim_side is not None and claim_side == mask_side and not interventional
    if claim == "wrong" and (follows or oracle_fix):
        return "reasoning", False
    if claim in ("none", None) and oracle_fix:
        return "reasoning", False
    inconsistent = (claim == "wrong") or (claim == "right" and oracle_fix)   # one reasoning test fires, the other not
    if gt_box is not None and gt_box >= TAU_MASK:
        return ("localisation:extent" if outcome in EXTENT else "localisation:miss"), inconsistent
    if gt_box is not None:
        return "mask", inconsistent
    return "unattributed", inconsistent
