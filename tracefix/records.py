"""Stage records: the contract between model adapters and the diagnosis engine.

One JSON line per (case, condition). An adapter can run in any Python environment or on any machine
(LENS, for example, needs its own environment); the engine only ever reads records.

A record carries what each of the four stages produced under one condition:
  perception    the visual features' evidence about the target (the survey and run scripts leave it empty; the
                perception check, tools/perception_probe.py, writes its results to its own files)
  reasoning     the rationale and the claims it makes
  localisation  the emitted action: box / points / segmentation token
  mask          the decoder's output, scored against the reference mask
plus `extra` (e.g. run time) and the provenance (git commit, time).
Conditions name what was done to the model or its input, e.g. `native`, `swap:<stage>:<oracle>` (one stage
replaced by an oracle), the side-readout conditions (`qswap`, `flip`, `flipswap`) or an edit of the rationale.
A planted fault is recorded in the case (`fault`), with the conditions run under it.
"""
import json
import pathlib
import subprocess
import time

SCHEMA = "tracefix.stage-record/0.1"
STAGES = ("perception", "reasoning", "localisation", "mask")


def _commit():
    try:
        return subprocess.run(["git", "-C", str(pathlib.Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:                                                         # noqa: BLE001
        return None


def record(case, condition, model, **stages):
    unknown = set(stages) - set(STAGES) - {"extra"}
    assert not unknown, f"unknown stage fields {unknown}"
    assert {"key", "case_id", "domain", "split"} <= set(case), case
    return {"schema": SCHEMA, "case": case, "condition": condition, "model": model,
            **{s: stages.get(s) for s in STAGES}, "extra": stages.get("extra"),
            "provenance": {"commit": _commit(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}}


class Writer:
    """Append-only JSONL, resumable: (case key, condition) pairs already written are skipped."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done = set()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.done.add((r["case"]["key"], r["condition"]))

    def has(self, key, condition):
        return (key, condition) in self.done

    def write(self, rec):
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.done.add((rec["case"]["key"], rec["condition"]))


def read(path):
    return [json.loads(l) for l in pathlib.Path(path).read_text().splitlines()]
