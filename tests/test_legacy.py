from pathlib import Path

from phishing.ml.legacy import match_legacy, scan, write_audit


def test_audit_and_exact_legacy_match(tmp_path: Path):
    root = tmp_path / "results"
    root.mkdir()
    (root / "metrics.csv").write_text(
        "dataset,profile,cleaning,strategy,model,seed,accuracy,f1\n"
        "hannousse,baseline,raw,S01,M00,42,0.9,0.8\n"
        "hannousse,baseline,raw,S02,M00,,0.91,0.82\n"
        "hannousse,baseline,raw,S03,M00,42,9.0,0.82\n"
    )
    entries = scan(root)
    assert len(entries) == 3
    assert sum(e["reuse_eligible"] for e in entries) == 1
    assert sum(e["metrics_valid"] for e in entries) == 2
    params = dict(dataset="hannousse", profile="baseline", cleaning="raw",
                  strategy="S01", model="M00", seed=42)
    assert match_legacy(entries, params, "0" * 64) is not None
    assert match_legacy(entries, {**params, "strategy": "S02"}, "0" * 64) is None
    summary = write_audit(entries, root, migrate=True)
    assert summary["historical_inputs_verified"] == 0
    assert (root / "registry" / "legacy_catalog.json").exists()


def test_ambiguous_signature_not_reusable(tmp_path: Path):
    root = tmp_path / "results"
    root.mkdir()
    (root / "metrics.csv").write_text(
        "dataset,profile,cleaning,strategy,model,seed,accuracy\n"
        "x,p,raw,S01,M00,1,0.8\n"
        "x,p,raw,S01,M00,1,0.9\n"
    )
    assert match_legacy(scan(root), {
        "dataset": "x", "profile": "p", "cleaning": "raw",
        "strategy": "S01", "model": "M00", "seed": 1,
    }, "0" * 64) is None
