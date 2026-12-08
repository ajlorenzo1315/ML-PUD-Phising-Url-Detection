from phishing.ml.fingerprint import (
    sha256_file,
    sha256_object,
)


def test_object_order_independence():
    first = {
        "a": 1,
        "b": 2,
    }

    second = {
        "b": 2,
        "a": 1,
    }

    assert sha256_object(first) == sha256_object(second)


def test_configuration_change():
    first = {
        "seed": 42,
    }

    second = {
        "seed": 123,
    }

    assert sha256_object(first) != sha256_object(second)


def test_file_hash_change(tmp_path):
    path = tmp_path / "dataset.txt"

    path.write_text(
        "original",
        encoding="utf-8",
    )

    first = sha256_file(path)

    path.write_text(
        "modified dataset",
        encoding="utf-8",
    )

    second = sha256_file(path)

    assert first != second
