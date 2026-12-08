import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import (
    CountVectorizer,
    HashingVectorizer,
    TfidfVectorizer,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phishing.features import FEATURE_NAMES


class SafeDenseTransformer(
    TransformerMixin,
    BaseEstimator,
):
    def __init__(self, maximum_mb=512):
        self.maximum_mb = maximum_mb

    def fit(self, features, labels=None):
        return self

    def transform(self, features):
        if not sparse.issparse(features):
            return features

        estimated_bytes = (
            features.shape[0] * features.shape[1] * features.dtype.itemsize
        )

        estimated_mb = estimated_bytes / 1024**2

        if estimated_mb > self.maximum_mb:
            raise MemoryError(
                "Dense conversion exceeds limit: "
                f"{estimated_mb:.2f} MB > "
                f"{self.maximum_mb} MB"
            )

        return features.toarray()


def build_text_vectorizer(
    branch,
    config,
):
    analyzer = branch["analyzer"]

    parameters = {
        "analyzer": analyzer,
        "ngram_range": tuple(branch["ngram_range"]),
        "lowercase": config.get("lowercase", False),
        "dtype": np.float32,
    }

    if analyzer == "word":
        parameters["token_pattern"] = r"(?u)\b\w+\b"

    kind = branch["type"]

    if kind == "hashing":
        return HashingVectorizer(
            **parameters,
            n_features=config.get("hashing_features", 16384),
            alternate_sign=False,
            norm="l2",
        )

    parameters.update(
        {
            "max_features": config.get("max_features", 10000),
            "min_df": config.get("min_df", 2),
        }
    )

    if kind == "count":
        return CountVectorizer(
            **parameters,
            binary=branch.get("binary", False),
        )

    if kind == "tfidf":
        return TfidfVectorizer(
            **parameters,
            sublinear_tf=True,
            norm="l2",
        )

    raise ValueError(f"Unknown vectorizer: {kind}")


def build_text_branch(
    branch,
    config,
    seed=42,
):
    vectorizer = build_text_vectorizer(
        branch,
        config,
    )

    steps = [
        ("vectorizer", vectorizer),
    ]

    if branch.get("svd", False):
        steps.append(
            (
                "projection",
                TruncatedSVD(
                    n_components=config.get("svd_components", 128),
                    random_state=seed,
                ),
            )
        )

    return Pipeline(steps)


def build_representation(
    config,
    seed=42,
):
    if config.get("id", "R01") == "R01":
        return "passthrough"

    transformers = []

    if config.get("numeric", False):
        transformers.append(
            (
                "numeric",
                StandardScaler(),
                list(FEATURE_NAMES),
            )
        )

    for index, branch in enumerate(config["branches"]):
        transformer = build_text_branch(
            branch,
            config,
            seed,
        )

        transformers.append(
            (
                f"text_{index}",
                transformer,
                "url_raw",
            )
        )

    if not transformers:
        raise ValueError("Empty representation")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )


def describe_representation(model, features):
    transformer=model.named_steps['representation']
    if isinstance(transformer,str): return {'representation_type':'numeric','output_dimensions':len(FEATURE_NAMES),'sparse':False,'branches':[]}
    values=transformer.transform(features.iloc[:256]); is_sparse=sparse.issparse(values)
    return {'representation_type':'sparse' if is_sparse else 'dense','output_dimensions':int(values.shape[1]),'sparse':is_sparse,'sample_density':float((values.nnz if is_sparse else np.count_nonzero(values))/max(1,values.shape[0]*values.shape[1])),'branches':[]}
