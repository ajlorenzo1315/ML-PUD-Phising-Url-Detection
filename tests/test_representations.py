import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from phishing.features import FEATURE_NAMES
from phishing.ml.representations import (
    SafeDenseTransformer,
    build_representation,
    build_text_vectorizer,
)


@pytest.fixture
def sample_urls():
    return [
        "https://example.com/account",
        "https://example.org/login",
        "https://example.net/payment",
        "https://example.edu/about",
        "https://example.com/contact",
        "https://example.org/support",
    ]


@pytest.mark.parametrize(
    "kind",
    ["count", "tfidf", "hashing"],
)
def test_vectorizer(
    sample_urls,
    kind,
):
    vectorizer = build_text_vectorizer(
        {
            "type": kind,
            "analyzer": "char",
            "ngram_range": [2, 3],
        },
        {
            "min_df": 1,
            "hashing_features": 1024,
            "max_features": 1000,
        },
    )

    transformed = vectorizer.fit_transform(sample_urls)

    assert transformed.shape[0] == 6

    assert sparse.issparse(transformed)

    assert np.isfinite(transformed.data).all()


def test_hashing_dimensions(
    sample_urls,
):
    vectorizer = build_text_vectorizer(
        {
            "type": "hashing",
            "analyzer": "char",
            "ngram_range": [2, 5],
        },
        {"hashing_features": 4096},
    )

    transformed = vectorizer.transform(sample_urls)

    assert transformed.shape == (
        6,
        4096,
    )


def test_test_vocabulary_not_learned():
    vectorizer = build_text_vectorizer(
        {
            "type": "tfidf",
            "analyzer": "word",
            "ngram_range": [1, 1],
        },
        {"min_df": 1},
    )

    vectorizer.fit(
        [
            "https://example.com/login",
            "https://example.org/account",
        ]
    )

    before = vectorizer.vocabulary_.copy()

    vectorizer.transform(["https://unseen.test/unknownword"])

    assert vectorizer.vocabulary_ == before

    assert "unknownword" not in vectorizer.vocabulary_


def test_hybrid_representation(
    sample_urls,
):
    features = pd.DataFrame(
        np.ones((6, 38)),
        columns=FEATURE_NAMES,
    )

    features["url_raw"] = sample_urls

    transformer = build_representation(
        {
            "id": "R17",
            "numeric": True,
            "min_df": 1,
            "max_features": 100,
            "branches": [
                {
                    "type": "tfidf",
                    "analyzer": "char",
                    "ngram_range": [2, 3],
                }
            ],
        }
    )

    transformed = transformer.fit_transform(features)

    assert transformed.shape[0] == 6

    assert transformed.shape[1] > 38


def test_dense_conversion():
    matrix = sparse.csr_matrix(np.eye(10))

    transformer = SafeDenseTransformer(maximum_mb=1)

    result = transformer.fit_transform(matrix)

    assert isinstance(
        result,
        np.ndarray,
    )


def test_dense_memory_limit():
    matrix = sparse.csr_matrix(
        (10000, 10000),
        dtype=np.float64,
    )

    transformer = SafeDenseTransformer(maximum_mb=1)

    with pytest.raises(MemoryError):
        transformer.fit_transform(matrix)
