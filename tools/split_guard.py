"""Test-split guard. The 109 test scans are evaluated once, through one cohort only: `totalseg_c1_test` (`E_COHORT`,
cohorts/totalseg_c1_test.json), which must hold test scans and nothing else. Every other cohort that holds a test
scan is refused.
"""
import pathlib

P3 = pathlib.Path(__file__).resolve().parents[1]
E_COHORT = "totalseg_c1_test"


def test_ids():
    return set((P3 / "splits/totalseg_test_ids.txt").read_text().split())


def check(cohort, cases):
    """Raise unless the cohort respects the split: E_COHORT holds test scans only; any other cohort holds none."""
    ids, test = {c["case_id"] for c in cases}, test_ids()
    if cohort == E_COHORT:
        if not ids <= test:
            raise SystemExit(f"{cohort}: holds {len(ids - test)} scan(s) outside the test split")
    elif ids & test:
        raise SystemExit(f"{cohort}: holds {len(ids & test)} test-split scan(s); only {E_COHORT} may")
