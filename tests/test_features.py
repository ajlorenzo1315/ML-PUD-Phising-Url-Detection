import math

import pytest

from phishing.features import (
    FEATURE_NAMES,
    digit_ratio,
    extract_features,
    is_shortener,
    shannon_entropy,
)


def test_feature_count():
    features = extract_features("https://example.com")

    assert len(features) == 38

    assert list(features) == FEATURE_NAMES


def test_numeric_features():
    features = extract_features("https://example.com/login?id=123")

    for value in features.values():
        assert isinstance(value, (int, float))

        assert math.isfinite(value)

        assert value >= 0


def test_length_features():
    url = "https://example.com/login"

    features = extract_features(url)

    assert features["url_length"] == len(url)

    assert features["hostname_length"] == 11

    assert features["path_length"] == 6


def test_https():
    features = extract_features("https://example.com")

    assert features["uses_https"] == 1


def test_missing_scheme():
    features = extract_features("example.com/login")

    assert features["scheme_missing"] == 1

    assert features["uses_https"] == 0


def test_ip():
    features = extract_features("http://192.0.2.1/login")

    assert features["has_ip"] == 1


def test_port():
    features = extract_features("https://example.com:8443")

    assert features["has_port"] == 1


def test_userinfo():
    features = extract_features("https://user@example.com")

    assert features["has_userinfo"] == 1


def test_subdomains():
    features = extract_features("https://a.b.example.co.uk")

    assert features["nb_subdomains"] == 2


def test_punycode():
    features = extract_features("https://mañana.example.com")

    assert features["punycode"] == 1


def test_shortener():
    assert is_shortener("bit.ly")

    assert is_shortener("www.bit.ly")

    assert not is_shortener("bit.ly.example.com")


def test_character_counts():
    url = "https://example.com/a-b_c?id=1&x=2"

    features = extract_features(url)

    assert features["nb_dots"] == 1

    assert features["nb_hyphens"] == 1

    assert features["nb_underscores"] == 1

    assert features["nb_equal"] == 2

    assert features["nb_ampersand"] == 1


def test_query_pairs():
    features = extract_features("https://example.com?a=1&b=2")

    assert features["query_pairs"] == 2


def test_hints():
    features = extract_features("https://login.example.com/verify/account")

    assert features["hints_host"] == 1

    assert features["hints_path"] == 2


def test_entropy_empty():
    assert shannon_entropy("") == 0.0


def test_entropy_constant():
    assert shannon_entropy("aaaa") == 0.0


def test_entropy_uniform():
    assert shannon_entropy("abcd") == pytest.approx(2.0)


def test_digit_ratio():
    assert digit_ratio("abc123") == 0.5

    assert digit_ratio("") == 0.0


def test_deterministic_features():
    url = "https://example.com/login"

    assert extract_features(url) == extract_features(url)


def test_no_label_leakage():
    assert "label" not in FEATURE_NAMES

    assert "source" not in FEATURE_NAMES

    assert "sample_id" not in FEATURE_NAMES

    assert "domain_group" not in FEATURE_NAMES
