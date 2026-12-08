def clean_dataset(df, policy="deduplicated"):
    if policy not in {
        "raw",
        "conflict_free",
        "deduplicated",
    }:
        raise ValueError(f"Unknown policy: {policy}")

    cleaned = df.copy()

    if not cleaned["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs")

    if not cleaned["label"].isin([0, 1]).all():
        raise ValueError("Invalid labels")

    label_counts = cleaned.groupby("url_hash")["label"].nunique()

    conflicts = label_counts[label_counts > 1].index

    conflict_mask = cleaned["url_hash"].isin(conflicts)

    report = {
        "policy": policy,
        "input_rows": len(cleaned),
        "conflicting_urls": len(conflicts),
        "conflicting_rows": int(conflict_mask.sum()),
        "duplicates_detected": int(cleaned["url_hash"].duplicated().sum()),
    }

    if policy in {
        "conflict_free",
        "deduplicated",
    }:
        cleaned = cleaned.loc[~conflict_mask]

    report["conflicting_rows_removed"] = len(df) - len(cleaned)

    before_deduplication = len(cleaned)

    if policy == "deduplicated":
        cleaned = cleaned.sort_values(["source", "sample_id"]).drop_duplicates(
            "url_hash"
        )

    cleaned = cleaned.reset_index(drop=True)

    report["duplicates_removed"] = before_deduplication - len(cleaned)

    report["output_rows"] = len(cleaned)

    if cleaned["label"].nunique() != 2:
        raise ValueError("Cleaning removed an entire class")

    return cleaned, report


def remove_overlap(
    training,
    evaluation,
    group_column="domain_group",
):
    url_mask = training["url_hash"].isin(evaluation["url_hash"])

    group_mask = training[group_column].isin(evaluation[group_column])

    removed = url_mask | group_mask

    filtered = training.loc[~removed].reset_index(drop=True)

    report = {
        "input_rows": len(training),
        "shared_url_rows": int(url_mask.sum()),
        "shared_group_rows": int(group_mask.sum()),
        "removed_rows": int(removed.sum()),
        "output_rows": len(filtered),
    }

    return filtered, report
