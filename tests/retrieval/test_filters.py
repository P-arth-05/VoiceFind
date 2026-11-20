from voicefind.common.types import Chunk, Document, QueryFilters, RetrievalResult
from voicefind.retrieval.filters import MetadataFilter, matches


def document(
    doc_id: str,
    path: str,
    filetype: str = "txt",
    mtime: float = 1_000.0,
) -> Document:
    return Document(
        doc_id=doc_id,
        path=path,
        filetype=filetype,
        content_hash="h",
        mtime=mtime,
    )


def chunk(chunk_id: str, doc_id: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text="body",
        chunk_index=0,
        start_offset=0,
        end_offset=4,
    )


class StubResolver:
    def __init__(self, chunks, documents):
        self._chunks = {c.chunk_id: c for c in chunks}
        self._documents = {d.doc_id: d for d in documents}

    def get_chunks(self, chunk_ids):
        return [self._chunks[cid] for cid in chunk_ids if cid in self._chunks]

    def get_document(self, doc_id):
        return self._documents.get(doc_id)


DOCS = [
    document("notes", "/home/u/os/notes.pdf", filetype="pdf", mtime=1_000.0),
    document("slides", "/home/u/os/lecture.pptx", filetype="pptx", mtime=2_000.0),
    document("recipe", "/home/u/food/recipe.txt", filetype="txt", mtime=3_000.0),
]
CHUNKS = [chunk("n1", "notes"), chunk("s1", "slides"), chunk("r1", "recipe")]


def ranked(chunk_ids):
    return [
        RetrievalResult(chunk_id=cid, score=1.0, rank=rank, source="bm25")
        for rank, cid in enumerate(chunk_ids, start=1)
    ]


def filterer() -> MetadataFilter:
    return MetadataFilter(StubResolver(CHUNKS, DOCS))


def test_empty_filters_are_a_passthrough():
    items = ranked(["n1", "s1", "r1"])

    assert filterer().apply(items, QueryFilters()) == items


def test_none_filters_are_a_passthrough():
    items = ranked(["n1", "s1"])

    assert filterer().apply(items, None) == items


def test_filters_disabled_by_default_in_the_dataclass():
    assert QueryFilters().is_empty() is True


def test_file_type_filter():
    kept = filterer().apply(ranked(["n1", "s1", "r1"]), QueryFilters(file_type="pdf"))

    assert [item.chunk_id for item in kept] == ["n1"]


def test_file_type_filter_is_case_and_dot_insensitive():
    kept = filterer().apply(ranked(["n1", "s1"]), QueryFilters(file_type=".PDF"))

    assert [item.chunk_id for item in kept] == ["n1"]


def test_filename_substring_filter():
    kept = filterer().apply(ranked(["n1", "s1", "r1"]), QueryFilters(filename_pattern="lect"))

    assert [item.chunk_id for item in kept] == ["s1"]


def test_filename_glob_filter():
    kept = filterer().apply(ranked(["n1", "s1", "r1"]), QueryFilters(filename_pattern="*.pptx"))

    assert [item.chunk_id for item in kept] == ["s1"]


def test_folder_prefix_filter():
    kept = filterer().apply(
        ranked(["n1", "s1", "r1"]), QueryFilters(folder_prefix="/home/u/os")
    )

    assert [item.chunk_id for item in kept] == ["n1", "s1"]


def test_folder_prefix_does_not_match_sibling_with_shared_prefix():
    docs = [
        document("inside", "/home/u/os/notes.txt"),
        document("sibling", "/home/u/oslo/notes.txt"),
    ]
    chunks = [chunk("i1", "inside"), chunk("x1", "sibling")]
    metadata_filter = MetadataFilter(StubResolver(chunks, docs))

    kept = metadata_filter.apply(ranked(["i1", "x1"]), QueryFilters(folder_prefix="/home/u/os"))

    assert [item.chunk_id for item in kept] == ["i1"]


def test_modified_after_filter():
    kept = filterer().apply(ranked(["n1", "s1", "r1"]), QueryFilters(modified_after=2_000.0))

    assert [item.chunk_id for item in kept] == ["s1", "r1"]


def test_modified_before_filter():
    kept = filterer().apply(ranked(["n1", "s1", "r1"]), QueryFilters(modified_before=2_000.0))

    assert [item.chunk_id for item in kept] == ["n1", "s1"]


def test_date_range_filter():
    kept = filterer().apply(
        ranked(["n1", "s1", "r1"]),
        QueryFilters(modified_after=1_500.0, modified_before=2_500.0),
    )

    assert [item.chunk_id for item in kept] == ["s1"]


def test_filters_combine_with_and():
    kept = filterer().apply(
        ranked(["n1", "s1", "r1"]),
        QueryFilters(folder_prefix="/home/u/os", file_type="pptx"),
    )

    assert [item.chunk_id for item in kept] == ["s1"]


def test_filter_preserves_ranking_order():
    kept = filterer().apply(ranked(["r1", "s1", "n1"]), QueryFilters(folder_prefix="/home/u/os"))

    assert [item.chunk_id for item in kept] == ["s1", "n1"]


def test_filter_returns_the_original_item_objects():
    items = ranked(["n1"])

    kept = filterer().apply(items, QueryFilters(file_type="pdf"))

    assert kept[0] is items[0]


def test_filter_that_excludes_everything_returns_empty():
    assert filterer().apply(ranked(["n1", "s1"]), QueryFilters(file_type="docx")) == []


def test_unresolvable_chunk_is_dropped():
    kept = filterer().apply(ranked(["missing", "n1"]), QueryFilters(file_type="pdf"))

    assert [item.chunk_id for item in kept] == ["n1"]


def test_chunk_whose_document_is_absent_is_dropped():
    chunks = [chunk("orphan", "no-such-doc")]
    metadata_filter = MetadataFilter(StubResolver(chunks, []))

    assert metadata_filter.apply(ranked(["orphan"]), QueryFilters(file_type="txt")) == []


def test_matches_helper_directly():
    pdf = document("notes", "/home/u/os/notes.pdf", filetype="pdf", mtime=1_000.0)

    assert matches(pdf, QueryFilters(file_type="pdf")) is True
    assert matches(pdf, QueryFilters(file_type="txt")) is False
    assert matches(pdf, QueryFilters()) is True
