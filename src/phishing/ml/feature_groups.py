from phishing.features import FEATURE_NAMES

FEATURE_GROUPS = {
    "length": [
        "url_length",
        "hostname_length",
        "path_length",
        "query_length",
        "fragment_length",
        "suffix_length",
    ],
    "structure": [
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
    ],
    "statistical": [
        "ratio_digits_url",
        "ratio_digits_host",
        "entropy_url",
        "entropy_host",
    ],
    "tokenization": [
        "host_tokens",
        "path_tokens",
        "max_host_token",
        "max_path_token",
    ],
    "phishing_hints": [
        "hints_host",
        "hints_path",
    ],
    "characters": [
        "query_pairs",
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
    ],
}


def validate_feature_groups():
    grouped = [feature for features in FEATURE_GROUPS.values() for feature in features]

    if len(grouped) != len(set(grouped)):
        raise ValueError("Duplicated features across groups")

    if set(grouped) != set(FEATURE_NAMES):
        missing = set(FEATURE_NAMES) - set(grouped)
        extra = set(grouped) - set(FEATURE_NAMES)

        raise ValueError(f"Missing: {missing}; Extra: {extra}")


def get_feature_subset(
    group,
    exclude=False,
):
    validate_feature_groups()

    if group not in FEATURE_GROUPS:
        raise ValueError(f"Unknown feature group: {group}")

    selected = set(FEATURE_GROUPS[group])

    return [feature for feature in FEATURE_NAMES if (feature in selected) != exclude]
