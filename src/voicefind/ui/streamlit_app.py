"""Streamlit UI (ARCHITECTURE.md §12, §15 of the folder plan).

Degrades by capability: the condition selector only offers conditions the server can actually
run, and the voice/answer/speech controls appear only when those backends are configured. The
file list and supporting passages always render — retrieval is the product (§1).

Run with:  streamlit run src/voicefind/ui/streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

from voicefind.ui.client import (
    ApiError,
    VoiceFindClient,
    build_filters,
    describe_condition,
)


def main() -> None:
    st.set_page_config(page_title="VoiceFind", page_icon="🔎", layout="wide")
    st.title("VoiceFind")
    st.caption("Local-first voice search over your own documents")

    base_url = st.sidebar.text_input(
        "API URL", value="http://127.0.0.1:8000", key="api_url"
    )
    client = VoiceFindClient(base_url=base_url)

    try:
        status = client.status()
    except ApiError as error:
        st.error(str(error))
        st.info("Start the API with:  python -m voicefind.api.main")
        return

    capabilities = status["capabilities"]
    conditions = status["available_conditions"]
    _render_sidebar(client, status, capabilities)

    if not status["documents"]:
        st.warning(
            "No documents are indexed yet. Set `ingestion.roots` in your config, then use "
            "**Re-index** in the sidebar."
        )

    condition = st.selectbox(
        "Retrieval method",
        options=conditions,
        format_func=describe_condition,
        index=len(conditions) - 1 if conditions else 0,
    )

    query = _query_input(client, capabilities)

    with st.expander("Filters (off by default)"):
        st.caption(
            "Filters are excluded from the primary evaluation conditions; they are a separate "
            "condition when measured."
        )
        file_type = st.selectbox("File type", ["", "pdf", "docx", "pptx", "txt"])
        filename_pattern = st.text_input("Filename contains or glob", placeholder="os_notes*")
        folder_prefix = st.text_input("Folder", placeholder="C:/Users/me/notes")

    want_answer = False
    if capabilities["answer_generation"]:
        want_answer = st.checkbox("Generate a grounded answer", value=False)
    else:
        st.caption("Answer generation is off: no local model is configured.")

    if st.button("Search", type="primary") and query:
        _run_search(
            client,
            query=query,
            condition=condition,
            filters=build_filters(file_type, filename_pattern, folder_prefix),
            want_answer=want_answer,
            capabilities=capabilities,
        )


def _render_sidebar(client: VoiceFindClient, status: dict, capabilities: dict) -> None:
    st.sidebar.metric("Documents", status["documents"])
    st.sidebar.metric("Passages", status["chunks"])

    st.sidebar.subheader("Capabilities")
    for name, enabled in capabilities.items():
        st.sidebar.write(f"{'✅' if enabled else '—'} {name.replace('_', ' ')}")

    if status["roots"]:
        st.sidebar.subheader("Indexed folders")
        for root in status["roots"]:
            st.sidebar.code(root, language=None)

    if st.sidebar.button("Re-index"):
        try:
            report = client.reindex()
        except ApiError as error:
            st.sidebar.error(str(error))
        else:
            st.sidebar.success(
                f"indexed {report['indexed']}, unchanged {report['unchanged']}, "
                f"deleted {report['deleted']}, passages {report['chunks']}"
            )
            if report["skipped_ocr"]:
                st.sidebar.warning(
                    f"{report['skipped_ocr']} PDF(s) skipped: no extractable text (OCR is out "
                    "of scope)"
                )


def _query_input(client: VoiceFindClient, capabilities: dict) -> str:
    """Typed query, optionally pre-filled from a voice recording.

    The transcript is shown and remains editable: the user should see what was heard before
    searching on it, and the typed and spoken forms are never silently conflated (§10).
    """
    if capabilities["voice_queries"]:
        recording = st.audio_input("Speak your query")
        if recording is not None and st.button("Transcribe"):
            try:
                result = client.transcribe(recording.getvalue())
            except ApiError as error:
                st.error(str(error))
            else:
                st.session_state["query"] = result["text"]
                st.caption(f"Transcribed with {result['model_name']} — edit if misheard")
    else:
        st.caption("Voice input is off: no ASR backend is configured.")

    return st.text_input("Query", key="query", placeholder="find my OS notes on deadlocks")


def _run_search(
    client: VoiceFindClient,
    query: str,
    condition: str,
    filters: dict | None,
    want_answer: bool,
    capabilities: dict,
) -> None:
    try:
        response = client.search(
            query, condition=condition, filters=filters, generate_answer=want_answer
        )
    except ApiError as error:
        st.error(str(error))
        return

    if response.get("answer"):
        st.subheader("Answer")
        st.write(response["answer"])
        st.caption(
            f"Generated by {response.get('answer_model')} from "
            f"{len(response.get('answer_citations', []))} passage(s) below"
        )
        if capabilities["spoken_answers"]:
            try:
                st.audio(client.speak(response["answer"]), format="audio/wav")
            except ApiError as error:
                st.caption(f"Speech unavailable: {error}")

    hits = response["hits"]
    st.subheader(f"{len(hits)} file(s) — {describe_condition(response['condition'])}")
    if not hits:
        st.info("No matching documents.")
        return

    for hit in hits:
        with st.container(border=True):
            st.markdown(f"**{hit['rank']}. {hit['filename']}**")
            st.caption(hit["path"])
            passage = hit["supporting_passage"]
            page = f" · page {passage['page_number']}" if passage["page_number"] else ""
            st.caption(f"best passage{page}")
            st.write(passage["text"])


if __name__ == "__main__":
    main()
