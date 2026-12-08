import pandas as pd

from phishing.datasets import read_dataset
from phishing.url_utils import normalize_url, sha256_text

SCHEMA_VERSION = "1.0"

SCHEMA_COLUMNS = [
    "sample_id",
    "url_hash",
    "url_raw",
    "url_normalized",
    "label",
    "original_label",
    "source",
    "source_version",
    "source_row",
    "source_id",
    "source_split",
    "hostname",
    "registered_domain",
    "public_suffix",
    "subdomain",
    "domain_group",
    "collected_at",
    "scheme_missing",
]


def standardize_dataset(path, name, config, source_split="unspecified"):
    df = read_dataset(path)

    url_column = config["url_column"]
    label_column = config["label_column"]

    label_mapping = {
        str(key): int(value) for key, value in config["label_mapping"].items()
    }

    required = {url_column, label_column}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    accepted = []
    rejected = []

    version = str(config["version"])

    date_column = config.get("date_column")

    if not date_column and name == "phreshphish":
        date_column = "date"

    dates = (
        pd.to_datetime(df[date_column], errors="coerce", utc=True)
        if date_column in df.columns
        else [None] * len(df)
    )

    id_column = config.get("id_column")

    source_ids = (
        df[id_column].astype(str).tolist()
        if id_column in df.columns
        else [None] * len(df)
    )

    for source_row, (url, original_label, date) in enumerate(
        zip(df[url_column], df[label_column], dates, strict=False)
    ):
        label_key = str(original_label).strip()

        try:
            if label_key not in label_mapping:
                raise ValueError("unknown_or_missing_label")

            label = label_mapping[label_key]

            if label not in {0, 1}:
                raise ValueError("invalid_binary_label")

            parsed = normalize_url(url)

            sample_id = sha256_text(f"{name}:{version}:{source_split}:{source_row}")

            accepted.append(
                {
                    **parsed,
                    "sample_id": sample_id,
                    "label": label,
                    "original_label": label_key,
                    "source": name,
                    "source_version": version,
                    "source_row": source_row,
                    "source_split": source_split,
                    "collected_at": (
                        date.isoformat()
                        if date is not None and not pd.isna(date)
                        else None
                    ),
                    "source_id": source_ids[source_row],
                }
            )

        except (ValueError, UnicodeError) as error:
            rejected.append(
                {
                    "source": name,
                    "source_version": version,
                    "source_split": source_split,
                    "source_row": source_row,
                    "original_label": label_key,
                    "reason": str(error),
                }
            )

    standardized = pd.DataFrame(accepted, columns=SCHEMA_COLUMNS)

    rejected_df = pd.DataFrame(
        rejected,
        columns=[
            "source",
            "source_version",
            "source_split",
            "source_row",
            "original_label",
            "reason",
        ],
    )

    standardized["label"] = standardized["label"].astype("int8")

    report = {
        "schema_version": SCHEMA_VERSION,
        "source": name,
        "source_version": version,
        "source_split": source_split,
        "input_rows": len(df),
        "accepted_rows": len(standardized),
        "rejected_rows": len(rejected_df),
        "legitimate_rows": int(standardized["label"].eq(0).sum()),
        "phishing_rows": int(standardized["label"].eq(1).sum()),
        "duplicate_urls": int(standardized["url_hash"].duplicated().sum()),
        "unique_domains": int(standardized["domain_group"].nunique()),
        "rejection_reasons": {
            str(key): int(value)
            for key, value in rejected_df["reason"].value_counts().items()
        },
    }

    return standardized, rejected_df, report
