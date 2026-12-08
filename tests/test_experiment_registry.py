from phishing.ml.experiment_registry import (
    ExperimentRegistry,
)


def test_register_experiment(tmp_path):
    registry = ExperimentRegistry(tmp_path / "test.sqlite")

    registry.register(
        fingerprint="abc123",
        experiment_id="S01_test",
        model_id="M01",
        seed=42,
        identity={"example": True},
    )

    record = registry.get("abc123")

    assert record["status"] == "pending"
    assert record["attempts"] == 0


def test_completed_experiment(tmp_path):
    registry = ExperimentRegistry(tmp_path / "test.sqlite")

    registry.register(
        "abc123",
        "S01_test",
        "M01",
        42,
        {},
    )

    registry.start("abc123")

    registry.complete(
        "abc123",
        3.5,
        "metrics.json",
    )

    record = registry.get("abc123")

    assert record["status"] == "completed"
    assert record["attempts"] == 1
    assert record["duration_seconds"] == 3.5


def test_interrupted_recovery(tmp_path):
    registry = ExperimentRegistry(tmp_path / "test.sqlite")

    registry.register(
        "abc123",
        "S01_test",
        "M01",
        42,
        {},
    )

    registry.start("abc123")

    recovered = registry.recover_interrupted()

    assert recovered == 1

    assert registry.get("abc123")["status"] == "interrupted"


def test_failed_experiment(tmp_path):
    registry = ExperimentRegistry(tmp_path / "test.sqlite")

    registry.register(
        "abc123",
        "S01_test",
        "M01",
        42,
        {},
    )

    registry.start("abc123")

    registry.fail(
        "abc123",
        "Synthetic error",
    )

    record = registry.get("abc123")

    assert record["status"] == "failed"
    assert record["error"] == "Synthetic error"


def test_duplicate_registration(tmp_path):
    registry = ExperimentRegistry(tmp_path / "test.sqlite")

    for _ in range(2):
        registry.register(
            "abc123",
            "S01_test",
            "M01",
            42,
            {},
        )

    assert registry.summary() == {"pending": 1}
