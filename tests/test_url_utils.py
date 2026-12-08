import pytest

from phishing.url_utils import normalize_url


def test_normalization():
    result = normalize_url("HTTPS://LOGIN.EXAMPLE.COM/Verify?id=123")

    assert result["url_normalized"] == ("https://login.example.com/Verify?id=123")


def test_registered_domain():
    result = normalize_url("https://login.secure.example.co.uk")

    assert result["registered_domain"] == "example.co.uk"

    assert result["subdomain"] == "login.secure"

    assert result["public_suffix"] == "co.uk"


def test_missing_scheme():
    result = normalize_url("example.com/login")

    assert result["scheme_missing"] is True

    assert result["url_normalized"] == ("example.com/login")


def test_ipv4():
    result = normalize_url("http://192.0.2.10/login")

    assert result["hostname"] == "192.0.2.10"

    assert result["registered_domain"] == ""

    assert result["domain_group"] == "192.0.2.10"


def test_ipv6():
    result = normalize_url("http://[2001:db8::1]:8080/login")

    assert result["url_normalized"] == ("http://[2001:db8::1]:8080/login")


def test_private_suffix():
    result = normalize_url("https://example.blogspot.com")

    assert result["registered_domain"] == ("example.blogspot.com")


def test_preserve_query():
    result = normalize_url("https://example.com/Login?a=1&b=2")

    assert result["url_normalized"] == ("https://example.com/Login?a=1&b=2")


def test_preserve_userinfo():
    result = normalize_url("https://account@example.com:443/login")

    assert result["url_normalized"] == ("https://account@example.com:443/login")


def test_preserve_empty_query():
    result = normalize_url("https://example.com/login?")

    assert result["url_normalized"].endswith("?")


def test_punycode():
    result = normalize_url("https://mañana.example.com")

    assert result["hostname"] == ("xn--maana-pta.example.com")


def test_hash_consistency():
    first = normalize_url("HTTPS://EXAMPLE.COM/login")

    second = normalize_url("https://example.com/login")

    assert first["url_hash"] == second["url_hash"]


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "https://",
        "https://example.com:99999",
        "https://example.com/\nlogin",
        "ftp://example.com",
        "https://example.com/a b",
    ],
)
def test_invalid_urls(url):
    with pytest.raises(ValueError):
        normalize_url(url)
