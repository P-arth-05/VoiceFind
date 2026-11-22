import { motion } from "framer-motion";
import { useEffect, useState } from "react";

import { splitCitations } from "../text";

interface Props {
  answer: string;
  model: string | null;
  refused: boolean;
  grounded: boolean;
  citationCount: number;
  canSpeak: boolean;
  speaking: boolean;
  onCite: (index: number) => void;
  onSpeak: () => void;
}

/** Jarvis's grounded answer, typed out progressively with clickable citations. */
export function AnswerPanel({ answer, model, refused, grounded, citationCount, canSpeak, speaking, onCite, onSpeak }: Props) {
  const [shown, setShown] = useState(0);
  const [revealed, setRevealed] = useState(false);

  useEffect(() => setRevealed(false), [answer]);

  useEffect(() => {
    setShown(0);
    // Finish in ~1.5 s regardless of length, so long answers don't drag.
    const step = Math.max(1, Math.ceil(answer.length / 90));
    const timer = window.setInterval(() => {
      setShown((current) => {
        if (current >= answer.length) {
          window.clearInterval(timer);
          return current;
        }
        return Math.min(answer.length, current + step);
      });
    }, 16);
    return () => window.clearInterval(timer);
  }, [answer]);

  if (!grounded && !revealed) {
    return (
      <motion.section className="answer answer--ungrounded" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} role="note">
        <header className="answer__head">
          <span className="answer__who">Jarvis</span>
          {model && <span className="answer__model">{model}</span>}
        </header>
        <p className="answer__text">
          I couldn't find this in your documents. The model replied without citing any of the passages below, so its
          reply may come from general knowledge rather than your files.
        </p>
        <button type="button" className="answer__reveal" onClick={() => setRevealed(true)}>
          Show the uncited reply anyway
        </button>
      </motion.section>
    );
  }

  const typing = shown < answer.length;
  const pieces = splitCitations(answer.slice(0, shown));

  return (
    <motion.section
      className={`answer ${refused ? "answer--refused" : ""} ${grounded ? "" : "answer--unverified"}`}
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      aria-live="polite"
    >
      <header className="answer__head">
        <span className="answer__who">Jarvis</span>
        {model && <span className="answer__model">{model}</span>}
        {!grounded && <span className="answer__flag">Not from your files</span>}
        {canSpeak && !refused && grounded && (
          <button type="button" className="answer__speak" onClick={onSpeak} disabled={speaking || typing}>
            {speaking ? "Speaking…" : "Read aloud"}
          </button>
        )}
      </header>
      <p className="answer__text">
        {pieces.map((piece, position) =>
          piece.kind === "text" ? (
            <span key={position}>{piece.value}</span>
          ) : piece.index >= 1 && piece.index <= citationCount ? (
            <button key={position} type="button" className="cite" onClick={() => onCite(piece.index)}>
              {piece.index}
            </button>
          ) : (
            <span key={position}>[{piece.index}]</span>
          ),
        )}
        {typing && <span className="caret" aria-hidden="true" />}
      </p>
      <footer className="answer__note">
        Generated locally from the passages below — check important details in the cited files.
      </footer>
    </motion.section>
  );
}
