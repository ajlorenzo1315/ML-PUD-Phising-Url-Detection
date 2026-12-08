"""Training subset diagnostics."""
import math
import pandas as pd


def normalized_entropy(values):
    p = values.value_counts(normalize=True)
    if p.empty:
        return None
    if len(p) == 1:
        return 0.0
    return -sum(float(v)*math.log(float(v)) for v in p)/math.log(len(p))


def total_variation_distance(original, sampled):
    p, q = original.value_counts(normalize=True), sampled.value_counts(normalize=True)
    if p.empty or q.empty:
        return None
    return float(p.subtract(q, fill_value=0).abs().sum()/2)


def categorical_diagnostics(original, subset, column, prefix):
    if column not in original or column not in subset:
        return {}
    a,b = original[column], subset[column]
    p = b.value_counts(normalize=True)
    return {f"original_unique_{prefix}": int(a.nunique()), f"unique_{prefix}": int(b.nunique()), f"{prefix}_coverage": b.nunique()/a.nunique() if a.nunique() else None, f"{prefix}_entropy": normalized_entropy(b), f"{prefix}_distribution_distance": total_variation_distance(a,b), f"{prefix}_max_share": float(p.max()) if not p.empty else None, f"{prefix}_missing_rate": float(b.isna().mean())}


def temporal_diagnostics(subset, date_column="collection_date"):
    if date_column not in subset:
        return {}
    dates = pd.to_datetime(subset[date_column], errors="coerce", utc=True, format="mixed")
    valid = dates.dropna()
    return {"timestamp_coverage": float(dates.notna().mean()), "oldest_timestamp": valid.min().isoformat() if len(valid) else None, "newest_timestamp": valid.max().isoformat() if len(valid) else None, "temporal_span_days": (valid.max()-valid.min()).total_seconds()/86400 if len(valid) else None}


def describe_training_subset(original, subset):
    if original.empty or subset.empty:
        raise ValueError("Empty partition")
    counts = subset["label"].value_counts().reindex([0,1], fill_value=0)
    a,b = int(counts[0]),int(counts[1])
    p = float(original["label"].eq(1).mean())
    result = {"train_samples":len(subset), "legitimate_samples":a, "phishing_samples":b, "legitimate_rate":a/len(subset), "phishing_rate":b/len(subset), "original_phishing_rate":p, "class_distribution_distance":abs(p-b/len(subset)), "imbalance_ratio":max(a,b)/min(a,b) if min(a,b) else None, "class_entropy":normalized_entropy(subset["label"])}
    result.update(categorical_diagnostics(original,subset,"domain_group","domains"))
    result.update(categorical_diagnostics(original,subset,"source","sources"))
    result.update(temporal_diagnostics(subset))
    if "url_hash" in subset:
        known = int(subset["url_hash"].notna().sum())
        unique = int(subset["url_hash"].nunique())
        result.update(unique_urls=unique,url_duplicate_rate=1-unique/known if known else None,url_hash_coverage=known/len(subset))
    return result
