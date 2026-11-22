import { AnimatePresence, motion } from "framer-motion";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  api,
  ApiError,
  CONDITION_LABELS,
  type AnswerResponse,
  type SearchResponse,
  type Status,
} from "./api";
import { AnswerPanel } from "./components/AnswerPanel";
import { JarvisOrb, type OrbState } from "./components/JarvisOrb";
import { ResultCard } from "./components/ResultCard";
import { SettingsDrawer, type Settings } from "./components/SettingsDrawer";
import { Waveform } from "./components/Waveform";
import { useLiveTranscription } from "./hooks/useLiveTranscription";
import { queryTerms, splitCitations } from "./text";

type Phase = "idle" | "searching" | "thinking" | "speaking";

const SETTINGS_KEY = "jarvis.settings";
const ANSWER_PASSAGES = 5;
const DEFAULT_SETTINGS: Settings = {
  condition: undefined,
  k: 10,
  filters: {},
  autoSearch: true,
  autoSpeak: false,
};

function loadSettings(): Settings {
  try {
    return { ...DEFAULT_SETTINGS, ...JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? "{}") };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

function greeting(): string {
  const hour = new Date().getHours();
  if (hour < 5) return "Burning the midnight oil?";
  if (hour < 12) return "Good morning.";
  if (hour < 17) return "Good afternoon.";
  return "Good evening.";
}

export default function App() {
  const [status, setStatus] = useState<Status | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [results, setResults] = useState<SearchResponse | null>(null);
  const [answer, setAnswer] = useState<AnswerResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [settings, setSettings] = useState<Settings>(loadSettings);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [reindexing, setReindexing] = useState(false);
  const [level, setLevel] = useState(0);
  const [focusedHit, setFocusedHit] = useState<number | null>(null);

  const live = useLiveTranscription();
  const searchId = useRef(0);
  const cardRefs = useRef<(HTMLLIElement | null)[]>([]);
  const audio = useRef<HTMLAudioElement | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const refreshStatus = useCallback(async () => {
    try {
      setStatus(await api.status());
      setConnectionError(null);
    } catch (failure) {
      setConnectionError(failure instanceof Error ? failure.message : "Can't reach the API");
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  useEffect(() => {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  }, [settings]);

  const stopSpeaking = useCallback(() => {
    audio.current?.pause();
    audio.current = null;
  }, []);

  const speak = useCallback(
    async (text: string) => {
      stopSpeaking();
      // Citation markers are for reading, not for listening.
      const spoken = text.replace(/\s*\[\d+(?:\s*,\s*\d+)*\]/g, "");
      setPhase("speaking");
      try {
        const blob = await api.speak(spoken);
        const url = URL.createObjectURL(blob);
        const player = new Audio(url);
        audio.current = player;
        player.onended = () => {
          URL.revokeObjectURL(url);
          setPhase((current) => (current === "speaking" ? "idle" : current));
        };
        await player.play();
      } catch (failure) {
        setError(failure instanceof Error ? failure.message : "Speech failed");
        setPhase("idle");
      }
    },
    [stopSpeaking],
  );

  const runSearch = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed) return;
      const id = ++searchId.current;
      stopSpeaking();
      setPhase("searching");
      setAnswer(null);
      setError(null);
      setFocusedHit(null);

      try {
        const response = await api.search(trimmed, {
          condition: settings.condition,
          k: settings.k,
          filters: settings.filters,
        });
        if (id !== searchId.current) return;
        setResults(response);

        if (!status?.capabilities.answer_generation || response.hits.length === 0) {
          setPhase("idle");
          return;
        }

        setPhase("thinking");
        const ids = response.hits.slice(0, ANSWER_PASSAGES).map((hit) => hit.supporting_passage.chunk_id);
        const generated = await api.answer(trimmed, ids);
        if (id !== searchId.current) return;
        setAnswer(generated);
        setPhase("idle");
        if (
          generated.answer &&
          !generated.refused &&
          generated.grounded !== false &&
          settings.autoSpeak &&
          status.capabilities.spoken_answers
        ) {
          void speak(generated.answer);
        }
      } catch (failure) {
        if (id !== searchId.current) return;
        setError(failure instanceof ApiError || failure instanceof Error ? failure.message : "Search failed");
        setPhase("idle");
      }
    },
    [settings, status, speak, stopSpeaking],
  );

  // Deep link: /app/?q=... runs that search once the API status is known.
  const deepLinkHandled = useRef(false);
  useEffect(() => {
    if (!status || deepLinkHandled.current) return;
    deepLinkHandled.current = true;
    const linked = new URLSearchParams(window.location.search).get("q");
    if (linked?.trim()) {
      setQuery(linked);
      void runSearch(linked);
    }
  }, [status, runSearch]);

  const toggleMic = useCallback(async () => {
    if (live.state === "listening") {
      const text = await live.stop();
      if (text) {
        setQuery(text);
        if (settings.autoSearch) void runSearch(text);
        else inputRef.current?.focus();
      }
      return;
    }
    if (live.state === "idle" || live.state === "error") {
      stopSpeaking();
      await live.start();
    }
  }, [live, runSearch, settings.autoSearch, stopSpeaking]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        if (live.state === "listening" || live.state === "connecting") live.cancel();
        stopSpeaking();
        setPhase((current) => (current === "speaking" ? "idle" : current));
        setDrawerOpen(false);
      }
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        inputRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [live, stopSpeaking]);

  const reindex = useCallback(async () => {
    setReindexing(true);
    try {
      await api.reindex();
      await refreshStatus();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Re-index failed");
    } finally {
      setReindexing(false);
    }
  }, [refreshStatus]);

  const terms = useMemo(() => queryTerms(results?.query ?? ""), [results]);

  // Map answer citations ([n] -> nth passage given to the model) onto result cards.
  const citedHits = useMemo(() => {
    const cited = new Set<number>();
    // A held-back (ungrounded) answer must not mark any result as its source.
    if (!answer?.answer || !results || answer.grounded === false) return cited;
    for (const piece of splitCitations(answer.answer)) {
      if (piece.kind !== "cite") continue;
      const chunkId = answer.citations[piece.index - 1];
      const hitIndex = results.hits.findIndex((hit) => hit.supporting_passage.chunk_id === chunkId);
      if (hitIndex >= 0) cited.add(hitIndex);
    }
    return cited;
  }, [answer, results]);

  const focusCitation = (index: number) => {
    const chunkId = answer?.citations[index - 1];
    const hitIndex = results?.hits.findIndex((hit) => hit.supporting_passage.chunk_id === chunkId) ?? -1;
    if (hitIndex < 0) return;
    setFocusedHit(hitIndex);
    cardRefs.current[hitIndex]?.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  const listening = live.state === "listening" || live.state === "connecting";
  const orbState: OrbState = listening
    ? "listening"
    : live.state === "finalizing" || phase === "searching" || phase === "thinking"
      ? "thinking"
      : phase === "speaking"
        ? "speaking"
        : connectionError || live.state === "error"
          ? "error"
          : "idle";

  const statusLine = (() => {
    if (connectionError) return connectionError;
    if (live.state === "connecting") return "Opening the microphone…";
    if (live.state === "listening") return "Listening… tap the mic when you're done";
    if (live.state === "finalizing") return "Transcribing…";
    if (phase === "searching") return `Searching ${status?.documents ?? ""} documents…`;
    if (phase === "thinking") return "Reading the top passages…";
    if (phase === "speaking") return "Speaking… press Esc to stop";
    if (results) {
      return `${results.hits.length} file${results.hits.length === 1 ? "" : "s"} · ${CONDITION_LABELS[results.condition]}`;
    }
    return "Ask for any file — type it, or tap the mic and say it.";
  })();

  const micAvailable = !!status?.capabilities.live_transcription;
  const busy = phase === "searching" || phase === "thinking" || live.state === "finalizing";

  return (
    <div className="app">
      <div className="backdrop" aria-hidden="true" />

      <header className="topbar">
        <div className="brand">
          <span className="brand__mark" />
          <span className="brand__name">JARVIS</span>
          <span className="brand__sub">VoiceFind</span>
        </div>
        <div className="topbar__right">
          <span className={`pulse ${status ? "pulse--on" : "pulse--off"}`} title={status ? "Connected" : "Not connected"} />
          <button type="button" className="icon-button" onClick={() => setDrawerOpen(true)} aria-label="Open settings">
            ⚙
          </button>
        </div>
      </header>

      <main className={`stage ${results ? "stage--compact" : ""}`}>
        <motion.div layout className="hero">
          {!results && <motion.p className="hero__greeting" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>{greeting()}</motion.p>}
          <JarvisOrb state={orbState} level={level} />
          <AnimatePresence mode="wait">
            <motion.p
              key={statusLine}
              className={`hero__status ${connectionError || live.error ? "hero__status--error" : ""}`}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              role="status"
            >
              {live.error ?? statusLine}
            </motion.p>
          </AnimatePresence>

          <AnimatePresence>
            {(listening || live.state === "finalizing") && (
              <motion.div
                className="live"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
              >
                <Waveform analyser={live.analyser} onLevel={setLevel} />
                <p className="live__text">{live.partial || <span className="live__hint">Say something like “find my OS notes on deadlocks”</span>}</p>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>

        <form
          className="searchbar"
          onSubmit={(event) => {
            event.preventDefault();
            void runSearch(query);
          }}
        >
          <input
            ref={inputRef}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Ask Jarvis for a file…"
            aria-label="Search query"
            disabled={listening}
          />
          {micAvailable && (
            <motion.button
              type="button"
              className={`mic ${listening ? "mic--on" : ""}`}
              onClick={() => void toggleMic()}
              disabled={live.state === "finalizing" || live.state === "connecting"}
              aria-label={listening ? "Stop listening" : "Speak your query"}
              whileTap={{ scale: 0.92 }}
            >
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M12 15a3 3 0 0 0 3-3V6a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3Zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-2.08A7 7 0 0 0 19 12h-2Z" />
              </svg>
            </motion.button>
          )}
          <button type="submit" className="go" disabled={!query.trim() || busy || listening}>
            {busy ? <span className="spinner" aria-label="Working" /> : "Search"}
          </button>
        </form>

        <AnimatePresence>
          {error && (
            <motion.div className="toast" initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} role="alert">
              {error}
              <button type="button" onClick={() => setError(null)} aria-label="Dismiss">
                ✕
              </button>
            </motion.div>
          )}
        </AnimatePresence>

        {phase === "thinking" && (
          <div className="answer answer--loading" aria-hidden="true">
            <span className="shimmer" />
            <span className="shimmer shimmer--short" />
          </div>
        )}

        {answer?.answer && (
          <AnswerPanel
            answer={answer.answer}
            model={answer.model}
            refused={answer.refused}
            grounded={answer.grounded !== false}
            citationCount={answer.citations.length}
            canSpeak={!!status?.capabilities.spoken_answers}
            speaking={phase === "speaking"}
            onCite={focusCitation}
            onSpeak={() => void speak(answer.answer!)}
          />
        )}

        {results && (
          <section className="results" aria-label="Results">
            {results.hits.length === 0 ? (
              <motion.p className="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
                Nothing matched. Try different words, or describe what's inside the file rather than its name — filenames
                aren't searched.
              </motion.p>
            ) : (
              <ul className="cards">
                <AnimatePresence mode="popLayout">
                  {results.hits.map((hit, index) => (
                    <ResultCard
                      key={`${results.query}-${hit.doc_id}`}
                      ref={(element) => {
                        cardRefs.current[index] = element;
                      }}
                      hit={hit}
                      terms={terms}
                      index={index}
                      cited={citedHits.has(index)}
                      focused={focusedHit === index}
                    />
                  ))}
                </AnimatePresence>
              </ul>
            )}
          </section>
        )}
      </main>

      <footer className="footer">
        Everything runs on this machine · Esc stops listening or speech · Ctrl K to type ·{" "}
        <a href="http://localhost:8501" target="_blank" rel="noreferrer">
          Classic interface
        </a>
      </footer>

      <SettingsDrawer
        open={drawerOpen}
        status={status}
        settings={settings}
        reindexing={reindexing}
        onChange={setSettings}
        onReindex={() => void reindex()}
        onClose={() => setDrawerOpen(false)}
      />
    </div>
  );
}
