import types
import pytest

from vector_manager import VectorDBManager


class DummyStore:
    def __init__(self, raise_on_get=False, raise_on_search=False):
        self._docs = {"ids": ["1"], "documents": ["Table: Voyages\n- VoyageId: int"]}
        self.raise_on_get = raise_on_get
        self.raise_on_search = raise_on_search

    def get(self):
        if self.raise_on_get:
            raise RuntimeError("disk read error")
        return self._docs

    def similarity_search(self, text, k=3):
        if self.raise_on_search:
            raise RuntimeError("hnsw segment error")
        return []


def test_safe_get_meta_recreate(monkeypatch):
    vm = VectorDBManager(db_path="chromadb_test")
    recreated = {"called": False}
    store = DummyStore(raise_on_get=True)

    def fake_recreate():
        recreated["called"] = True

    meta = vm._safe_get_meta(store, recreate=fake_recreate)
    assert recreated["called"] is True
    assert meta is None or isinstance(meta, dict)


def test_safe_similarity_search_recreate(monkeypatch):
    vm = VectorDBManager(db_path="chromadb_test")
    recreated = {"called": False}
    store = DummyStore(raise_on_search=True)

    def fake_recreate():
        recreated["called"] = True

    res = vm._safe_similarity_search(store, "q", 3, recreate=fake_recreate)
    assert recreated["called"] is True
    assert isinstance(res, list)


