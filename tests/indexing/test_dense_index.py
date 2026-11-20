import json
from pathlib import Path

import numpy as np
import pytest

from voicefind.common.types import Chunk
from voicefind.indexing.dense_index import DenseIndex, normalize


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        text=text,
        chunk_index=0,
        start_offset=0,
        end_offset=len(text),
    )


CHUNKS = [
    make_chunk("c1", "deadlock circular wait processes"),
    make_chunk("c2", "paging page table virtual address"),
    make_chunk("c3", "deadlock prevention breaks circular wait"),
]


def test_normalize_produces_unit_vectors():
    normalized = normalize(np.array([[3.0, 4.0], [1.0, 0.0]]))

    assert np.allclose(np.linalg.norm(normalized, axis=1), 1.0)


def test_normalize_leaves_zero_vectors_finite():
    normalized = normalize(np.array([[0.0, 0.0]]))

    assert np.all(np.isfinite(normalized))


def test_normalize_rejects_wrong_shape():
    with pytest.raises(ValueError):
        normalize(np.array([1.0, 2.0]))


def test_build_indexes_every_chunk(embedder):
    index = DenseIndex.build(CHUNKS, embedder)

    assert len(index) == 3
    assert index.chunk_ids == ["c1", "c2", "c3"]
    assert index.model_name == embedder.model_name
    assert index.dimension == embedder.dimension


def test_build_respects_batching(embedder):
    index = DenseIndex.build(CHUNKS, embedder, batch_size=1)

    assert index.chunk_ids == ["c1", "c2", "c3"]


def test_build_on_empty_corpus(embedder):
    index = DenseIndex.build([], embedder)

    assert len(index) == 0
    assert index.search(np.ones((1, embedder.dimension)), k=5) == []


def test_search_ranks_similar_chunks_first(embedder):
    index = DenseIndex.build(CHUNKS, embedder)
    query = embedder.encode(["deadlock circular wait"])

    results = index.search(query, k=3)

    assert [chunk_id for chunk_id, _ in results][:2] == ["c1", "c3"]


def test_search_scores_are_cosine_bounded(embedder):
    index = DenseIndex.build(CHUNKS, embedder)

    results = index.search(embedder.encode(["paging"]), k=3)

    assert all(-1.0001 <= score <= 1.0001 for _, score in results)


def test_search_respects_k(embedder):
    index = DenseIndex.build(CHUNKS, embedder)

    assert len(index.search(embedder.encode(["deadlock"]), k=1)) == 1


def test_search_k_larger_than_corpus(embedder):
    index = DenseIndex.build(CHUNKS, embedder)

    assert len(index.search(embedder.encode(["deadlock"]), k=99)) == 3


def test_search_with_non_positive_k(embedder):
    index = DenseIndex.build(CHUNKS, embedder)

    assert index.search(embedder.encode(["deadlock"]), k=0) == []
    assert index.search(embedder.encode(["deadlock"]), k=-1) == []


def test_search_is_deterministic(embedder):
    index = DenseIndex.build(CHUNKS, embedder)
    query = embedder.encode(["deadlock circular"])

    assert index.search(query, k=3) == index.search(query, k=3)


def test_add_rejects_dimension_mismatch(embedder):
    index = DenseIndex(dimension=embedder.dimension, model_name=embedder.model_name)

    with pytest.raises(ValueError, match="dimension"):
        index.add(["c1"], np.ones((1, embedder.dimension + 1), dtype=np.float32))


def test_add_rejects_length_mismatch(embedder):
    index = DenseIndex(dimension=embedder.dimension, model_name=embedder.model_name)

    with pytest.raises(ValueError):
        index.add(["c1", "c2"], np.ones((1, embedder.dimension), dtype=np.float32))


def test_add_empty_batch_is_a_noop(embedder):
    index = DenseIndex(dimension=embedder.dimension, model_name=embedder.model_name)

    index.add([], np.zeros((0, embedder.dimension), dtype=np.float32))

    assert len(index) == 0


def test_save_and_load_roundtrip(tmp_path: Path, embedder):
    index = DenseIndex.build(CHUNKS, embedder)
    path = tmp_path / "nested" / "dense.faiss"
    index.save(path)

    loaded = DenseIndex.load(path)

    assert loaded.chunk_ids == index.chunk_ids
    assert loaded.model_name == index.model_name
    assert loaded.dimension == index.dimension
    query = embedder.encode(["deadlock circular"])
    assert loaded.search(query, k=3) == index.search(query, k=3)


def test_sidecar_records_model_for_reproducibility(tmp_path: Path, embedder):
    path = tmp_path / "dense.faiss"
    DenseIndex.build(CHUNKS, embedder).save(path)

    sidecar = json.loads((tmp_path / "dense.faiss.meta.json").read_text(encoding="utf-8"))

    assert sidecar["model_name"] == embedder.model_name
    assert sidecar["chunk_ids"] == ["c1", "c2", "c3"]
    assert sidecar["format_version"] == 1


def test_index_does_not_persist_chunk_text(tmp_path: Path, embedder):
    path = tmp_path / "dense.faiss"
    DenseIndex.build(CHUNKS, embedder).save(path)

    assert "circular wait processes" not in path.read_bytes().decode("latin-1")
    assert "circular wait processes" not in (
        tmp_path / "dense.faiss.meta.json"
    ).read_text(encoding="utf-8")


def test_load_rejects_unknown_format_version(tmp_path: Path, embedder):
    path = tmp_path / "dense.faiss"
    DenseIndex.build(CHUNKS, embedder).save(path)
    sidecar_path = tmp_path / "dense.faiss.meta.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["format_version"] = 99
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")

    with pytest.raises(ValueError, match="format version"):
        DenseIndex.load(path)


def test_constructor_rejects_id_vector_count_mismatch(embedder):
    index = DenseIndex.build(CHUNKS, embedder)

    with pytest.raises(ValueError, match="chunk_ids"):
        DenseIndex(
            dimension=index.dimension,
            model_name=index.model_name,
            chunk_ids=["only-one"],
            index=index._index,
        )
