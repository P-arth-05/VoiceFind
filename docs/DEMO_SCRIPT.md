# VoiceFind — Live Demo Script (about 5 minutes)

**Roles.** Parth drives the laptop; Ashwin narrates. Ayush and Krishna watch the time and
take over if something fails. Swap roles freely — but rehearse with the roles you will use.

**The golden rule:** rehearse every query below on the *exact* document folder and laptop you will
present with, and replace any query that does not give a good result. The queries here worked
on our corpus; a different folder needs its own. Never claim during the demo that a result is
"correct" unless you checked it beforehand.

## T-30 minutes: set-up

1. Laptop on power, notifications off, display mirrored to the projector, browser zoom ~125%.
2. PowerShell in the project folder (if the venue has no internet, run `$env:HF_HUB_OFFLINE = "1"` first):
   ```powershell
   .venv\Scripts\python -m voicefind.api.main --config configs/local.yaml
   ```
   Wait for `Uvicorn running on http://127.0.0.1:8000`.
3. Open `http://127.0.0.1:8000/status`: check the document count and that every capability is `true`.
4. Open `http://127.0.0.1:8000/app/` in Edge or Chrome.
5. **Warm-up** (the first use of each model is slow): one typed search, one voice search, one answer.
6. Open the Streamlit fallback in a second PowerShell window and leave it in a background tab:
   `.venv\Scripts\streamlit run src/voicefind/ui/streamlit_app.py`.
7. Have slide 17 (the screenshot) ready as the last resort.

## The demo

| # | Do | Say (Ashwin) | Proves |
|---|---|---|---|
| 1 | Type **"explain the attention mechanism in transformers"** → Search. | "Results in about a second. Each card is a file, and the highlighted passage is the chunk that ranked it — the supporting passage from our aggregation step." | Hybrid + rerank search, passages, page-level evidence |
| 2 | ⚙ Settings → *Retrieval method* → **Keyword (BM25)**. Search **"how computers communicate with each other"**. Then switch to **Hybrid + rerank** and search again. | "BM25 needs shared words. The hybrid with the cross-encoder understands that this is about networking — TCP and UDP notes — even without those words." *(Only say this if the rehearsal showed it. If BM25 does just as well, say so: it is a strong baseline.)* | The four conditions are switchable; lexical vs semantic |
| 3 | Click the **mic**, say clearly: **"Show me the notes where I studied deadlocks."** Stop. | "Captions come live from Whisper tiny. When I stop, Whisper small makes the final transcript, which is the text that is searched — the same model our evaluation measures. Audio never touches the disk." | Voice path, live WebSocket transcription |
| 4 | The **Jarvis answer** is generated automatically after every search and appears under the search bar (the result cards come first). Click a **[1]** citation, then **Read aloud**. | "A 1.5-billion-parameter model running on this CPU writes an answer only from the top three passages and must cite them. Clicking a citation jumps to its file." | Local RAG with citations, SAPI speech |
| 5 | Type **"who won the 2018 football world cup?"** | "Nothing in our files is about this. Jarvis either refuses or the answer fails our grounding check — it is flagged and never read aloud." | Grounding check / no hallucinated answers |
| 6 *(optional, 20 s)* | Turn **Wi-Fi off**, run any search again. | "Still works. Everything runs on 127.0.0.1." | Local-first privacy |

Timing: answers take about 8–40 s on a CPU. Keep talking while one generates — point out the
result cards, which appear first.

## If something goes wrong

| Problem | Do this |
|---|---|
| Mic not working | Skip step 3 and type the query instead. Mention it is the same pipeline after transcription. |
| Answer very slow | Move on to step 5 and come back to the answer later; do not wait in silence. |
| Answer flagged as ungrounded in step 4 | Explain it honestly — that is the grounding check working. Try a more specific question about a topic you know is in the files. |
| Jarvis page broken | Switch to the Streamlit tab (localhost:8501): same API, same results. |
| API crashed / laptop frozen | Go to slide 17 (screenshot) and walk through it. Restart the API in the background if there is time. |

## After the demo

Hand over to Krishna: *"That is what it does. Now — how do we know whether it is any good?"*
