"""
Rating filter of the Milvus search path (utils/milvus_vectordb.search_similar_movies),
checked with a fake collection so no Milvus server is needed.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "utils"))

pytest.importorskip("pymilvus")
pytest.importorskip("sentence_transformers")
import milvus_vectordb as mv  # noqa: E402


class _Model:
    def encode(self, text, **kw):
        return np.ones(4, dtype=np.float32)


class _Collection:
    def __init__(self):
        self.expr = "unset"

    def search(self, **kw):
        self.expr = kw.get("expr")
        return []


def _expr(**filters):
    col = _Collection()
    mv.search_similar_movies(col, _Model(), "space robots", top_k=5, **filters)
    return col.expr


def test_min_and_max_rating_are_both_applied():
    assert _expr(min_rating=6.0, max_rating=9.0) == "vote_average >= 6.0 and vote_average <= 9.0"


def test_swapped_rating_bounds_are_corrected():
    assert _expr(min_rating=9.0, max_rating=6.0) == "vote_average >= 6.0 and vote_average <= 9.0"


def test_single_rating_bound():
    assert _expr(min_rating=7.5) == "vote_average >= 7.5"
    assert _expr(max_rating=5.0) == "vote_average <= 5.0"
