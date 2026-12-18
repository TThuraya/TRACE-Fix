"""Session object for VisionReasoner, and the reader of the image side named in a rationale."""
import re

LAT = re.compile(r"\b(left|right)\b", re.I)


def lateral_claim(text):
    """The side a rationale names, in image coordinates.
    Returns 'left', 'right', or None when the rationale names both sides or neither."""
    think = text.split("</think>")[0]
    s = {w.lower() for w in LAT.findall(think)}
    return s.pop() if len(s) == 1 else None


class Battery:
    """Holds the language model, processor and device of a loaded VisionReasonerModel and freezes its weights."""

    #: cap on generated tokens when the model continues from a given rationale
    MAX_NEW = 1024

    def __init__(self, model, device):
        self.m = model
        self.rm, self.proc = model.reasoning_model, model.processor
        self.dev = device
        for p in self.rm.parameters():
            p.requires_grad_(False)
