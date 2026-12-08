from collections import Counter
from functools import cache
from importlib.resources import files
import ipaddress
import math
import re
from urllib.parse import urlsplit

from phishing.url_utils import normalize_url

FEATURE_SCHEMA_VERSION = "url_v1"

FEATURE_NAMES = [
    # A. Length features
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "fragment_length",
    "suffix_length",
    # B. Structural features
    "has_ip",
    "uses_https",
    "scheme_missing",
    "has_port",
    "has_userinfo",
    "nb_subdomains",
    "shortener_host",
    "punycode",
    "hyphen_host",
    "www_labels",
    "query_pairs",
    # C. Statistical features
    "ratio_digits_url",
    "ratio_digits_host",
    "entropy_url",
    "entropy_host",
    # D. Lexical features
    "host_tokens",
    "path_tokens",
    "max_host_token",
    "max_path_token",
    "hints_host",
    "hints_path",
    # E. Character features
    "nb_dots",
    "nb_hyphens",
    "nb_underscores",
    "nb_slashes",
    "nb_at",
    "nb_question",
    "nb_equal",
    "nb_ampersand",
    "nb_percent",
    "nb_colon",
    "nb_tilde",
]


CHARACTER_FEATURES = {
    "nb_dots": ".",
    "nb_hyphens": "-",
    "nb_underscores": "_",
    "nb_slashes": "/",
    "nb_at": "@",
    "nb_question": "?",
    "nb_equal": "=",
    "nb_ampersand": "&",
    "nb_percent": "%",
    "nb_colon": ":",
    "nb_tilde": "~",
}


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


@cache
def load_resource(filename):
    resource = files("phishing").joinpath("resources", filename)

    return frozenset(
        line.strip().lower()
        for line in resource.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )


def shannon_entropy(value):
    if not value:
        return 0.0

    length = len(value)

    counts = Counter(value)

    return -sum(
        (count / length) * math.log2(count / length) for count in counts.values()
    )


def digit_ratio(value):
    if not value:
        return 0.0

    return sum(char in "0123456789" for char in value) / len(value)


def tokenize(value):
    return TOKEN_PATTERN.findall(value)


def max_token_length(tokens):
    return max((len(token) for token in tokens), default=0)


def count_hints(tokens):
    hints = load_resource("phishing_hints.txt")

    return sum(token.lower() in hints for token in tokens)


def is_ip_address(hostname):
    try:
        ipaddress.ip_address(hostname.rstrip("."))

        return True

    except ValueError:
        return False


def is_shortener(hostname):
    shorteners = load_resource("shorteners.txt")

    hostname = hostname.lower().rstrip(".")

    return any(
        hostname == domain or hostname.endswith("." + domain) for domain in shorteners
    )


def extract_features(url, normalized=None):
    """
    Extract the 38 URL-v1 features.

    URL normalization and feature extraction
    are performed offline.

    Parameters
    ----------
    url : str
        Original URL.

    normalized : dict, optional
        Previously computed normalization metadata.

    Returns
    -------
    dict
        Ordered URL feature representation.
    """

    metadata = normalize_url(url) if normalized is None else normalized

    raw_url = url.strip()

    normalized_url = metadata["url_normalized"]

    hostname = metadata["hostname"]

    suffix = metadata["public_suffix"]

    subdomain = metadata["subdomain"]

    scheme_missing = bool(metadata["scheme_missing"])

    # Add a temporary scheme only for parsing.
    if normalized_url.startswith("//"):
        candidate = "http:" + normalized_url

    elif scheme_missing:
        candidate = "http://" + normalized_url

    else:
        candidate = normalized_url

    parsed = urlsplit(candidate)

    path = parsed.path

    query = parsed.query

    fragment = parsed.fragment

    host_tokens = tokenize(hostname)

    path_tokens = tokenize(path)

    host_labels = hostname.rstrip(".").split(".")

    subdomain_labels = [label for label in subdomain.split(".") if label]

    features = {
        # A. Length features
        "url_length": len(raw_url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "fragment_length": len(fragment),
        "suffix_length": len(suffix),
        # B. Structural features
        "has_ip": int(is_ip_address(hostname)),
        "uses_https": int(not scheme_missing and parsed.scheme.lower() == "https"),
        "scheme_missing": int(scheme_missing),
        "has_port": int(parsed.port is not None),
        "has_userinfo": int(parsed.username is not None),
        "nb_subdomains": len(subdomain_labels),
        "shortener_host": int(is_shortener(hostname)),
        "punycode": int(any(label.startswith("xn--") for label in host_labels)),
        "hyphen_host": int("-" in hostname),
        "www_labels": sum(label == "www" for label in host_labels),
        "query_pairs": sum(bool(field) for field in query.split("&")),
        # C. Statistical features
        "ratio_digits_url": digit_ratio(raw_url),
        "ratio_digits_host": digit_ratio(hostname),
        "entropy_url": shannon_entropy(raw_url),
        "entropy_host": shannon_entropy(hostname),
        # D. Lexical features
        "host_tokens": len(host_tokens),
        "path_tokens": len(path_tokens),
        "max_host_token": max_token_length(host_tokens),
        "max_path_token": max_token_length(path_tokens),
        "hints_host": count_hints(host_tokens),
        "hints_path": count_hints(path_tokens),
    }

    # E. Character features

    features.update(
        {
            name: raw_url.count(character)
            for name, character in CHARACTER_FEATURES.items()
        }
    )

    if set(features) != set(FEATURE_NAMES):
        raise RuntimeError("Feature schema mismatch")

    return {name: features[name] for name in FEATURE_NAMES}
