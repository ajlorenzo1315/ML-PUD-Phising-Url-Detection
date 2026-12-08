from pathlib import Path

from phishing.ml.registry import ExperimentRegistry, fingerprint, normalize_signature


def test_fingerprint_changes_with_actual_features_and_parameters(tmp_path: Path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "benchmark_ml.py").write_text("print(1)\n")
    (tmp_path / "splits.json").write_text('{"train":[1],"test":[2]}')
    (tmp_path / "features.parquet").write_bytes(b"first features")
    params = {"dataset": "abc", "model": "M00", "strategy": "S01", "seed": 42}

    def get(**changes):
        return fingerprint(tmp_path, {**params, **changes}, manifest="splits.json",
                           features=["features.parquet"], code=["scripts/benchmark_ml.py"])[0]

    first = get()
    assert first == get()
    assert first != get(storage="metrics_only")
    (tmp_path / "features.parquet").write_bytes(b"modified features")
    assert first != get()


def test_claim_and_resume(tmp_path: Path):
    reg = ExperimentRegistry(tmp_path / "registry.sqlite")
    params = {"dataset": "abc", "model": "M00"}
    assert reg.claim("abc", params, {"test": 1}) == "execute"
    assert reg.claim("abc", params, {"test": 1}) == "busy"
    output = tmp_path / "metrics.csv"
    output.write_text("accuracy\n0.99\n")
    reg.finish("abc", output)
    assert reg.claim("abc", params, {"test": 1}) == "skip_completed"
    assert reg.claim("abc", params, {"test": 1}, force=True) == "execute"
    reg.stop("abc", "failed", "test")
    assert reg.claim("abc", params, {"test": 1}) == "execute"
    assert reg.summary()["running"] == 1


def test_signatures_require_six_explicit_dimensions():
    assert normalize_signature({"dataset": "d", "model": "m"}) is None
    assert normalize_signature({"dataset": "d", "profile": "p", "cleaning": "c",
                                "strategy": "s", "model": "m", "seed": 42}) == {
        "dataset": "d", "profile": "p", "cleaning": "c", "strategy": "s",
        "model": "m", "seed": "42",
    }


def test_legacy_reuse_requires_opt_in_even_after_prior_reuse(tmp_path: Path):
    reg = ExperimentRegistry(tmp_path / "registry.sqlite")
    metrics = tmp_path / "prior.csv"
    metrics.write_text("accuracy\n0.8\n")
    params = {"dataset": "abc", "profile": "baseline", "cleaning": "raw",
              "strategy": "S01", "model": "M00", "seed": 42}
    match = {"result_file": str(metrics), "legacy_id": "legacy-one"}
    assert reg.claim("abc", params, {}, legacy_match=match) == "execute"
    reg.stop("abc", "interrupted")
    # New fingerprint, explicit trust: first reuse.
    assert reg.claim("def", params, {}, legacy_match=match, allow_legacy=True) == "skip_legacy"
    assert reg.claim("def", params, {}, allow_legacy=True) == "skip_legacy"
    # Without the flag we must re-run, even when catalogued previously.
    assert reg.claim("def", params, {}, allow_legacy=False) == "execute"
