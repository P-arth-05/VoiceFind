import { motion } from "framer-motion";
import { forwardRef } from "react";

import type { Hit } from "../api";
import { excerpt, highlight } from "../text";

interface Props {
  hit: Hit;
  terms: string[];
  index: number;
  cited: boolean;
  focused: boolean;
}

const TYPE_ICONS: Record<string, string> = { pdf: "PDF", docx: "DOC", pptx: "PPT", txt: "TXT" };

export const ResultCard = forwardRef<HTMLLIElement, Props>(function ResultCard(
  { hit, terms, index, cited, focused },
  ref,
) {
  const passage = hit.supporting_passage;
  const segments = highlight(excerpt(passage.text, terms), terms);
  const folder = hit.path.replace(/\\/g, "/").split("/").slice(-3, -1).join(" / ");

  return (
    <motion.li
      ref={ref}
      layout
      className={`card ${cited ? "card--cited" : ""} ${focused ? "card--focused" : ""}`}
      initial={{ opacity: 0, y: 24, scale: 0.97 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, y: -12 }}
      transition={{ delay: index * 0.06, type: "spring", stiffness: 260, damping: 24 }}
      whileHover={{ y: -3 }}
    >
      <div className="card__head">
        <span className="card__rank">{hit.rank}</span>
        <span className={`card__type card__type--${hit.filetype}`}>{TYPE_ICONS[hit.filetype] ?? hit.filetype}</span>
        <div className="card__title">
          <h3 title={hit.filename}>{hit.filename}</h3>
          <p className="card__path" title={hit.path}>
            {folder || "corpus root"}
            {passage.page_number ? ` · ${hit.filetype === "pptx" ? "slide" : "page"} ${passage.page_number}` : ""}
          </p>
        </div>
        {cited && <span className="card__badge">cited</span>}
      </div>
      <p className="card__passage">
        {segments.map((segment, position) =>
          segment.kind === "match" ? <mark key={position}>{segment.value}</mark> : <span key={position}>{segment.value}</span>,
        )}
      </p>
      <button
        type="button"
        className="card__copy"
        onClick={() => void navigator.clipboard?.writeText(hit.path)}
        title="Copy the file path"
      >
        Copy path
      </button>
    </motion.li>
  );
});
