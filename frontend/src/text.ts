// Pure text helpers, kept out of components so they can be unit-tested.

export type Segment = { kind: "text"; value: string } | { kind: "match"; value: string };

const STOPWORDS = new Set([
  "the", "and", "for", "you", "can", "send", "find", "my", "me", "that", "this", "where",
  "what", "have", "with", "from", "about", "please", "one", "did", "our", "your",
  "give", "show", "get", "want", "need", "some", "any", "was", "are", "is", "of", "on", "in",
]);

/** Query terms worth highlighting: 3+ characters and not a filler word. */
export function queryTerms(query: string): string[] {
  const terms = query
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter((term) => term.length >= 3 && !STOPWORDS.has(term));
  return [...new Set(terms)];
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Split `text` into plain and matching segments for highlighting, case-insensitively. */
export function highlight(text: string, terms: string[]): Segment[] {
  if (!terms.length || !text) return [{ kind: "text", value: text }];
  const pattern = new RegExp(`(${terms.map(escapeRegExp).join("|")})`, "giu");
  const lowered = new Set(terms.map((term) => term.toLowerCase()));
  return text
    .split(pattern)
    .filter((part) => part.length > 0)
    .map((part) =>
      lowered.has(part.toLowerCase())
        ? { kind: "match" as const, value: part }
        : { kind: "text" as const, value: part },
    );
}

export type AnswerPiece = { kind: "text"; value: string } | { kind: "cite"; index: number };

/**
 * Split an answer into text and citation markers. The backend's grounded prompt asks the model
 * to cite excerpts as [1], [2]...; marker n refers to citations[n - 1]. Also accepts "[1, 2]".
 */
export function splitCitations(answer: string): AnswerPiece[] {
  const pieces: AnswerPiece[] = [];
  const pattern = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
  let last = 0;
  for (const match of answer.matchAll(pattern)) {
    const start = match.index ?? 0;
    if (start > last) pieces.push({ kind: "text", value: answer.slice(last, start) });
    for (const number of match[1].split(",")) {
      pieces.push({ kind: "cite", index: Number(number.trim()) });
    }
    last = start + match[0].length;
  }
  if (last < answer.length) pieces.push({ kind: "text", value: answer.slice(last) });
  return pieces;
}

/** Trim a long passage around its first query match so the relevant part is visible. */
export function excerpt(text: string, terms: string[], maxLength = 320): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= maxLength) return clean;
  const lower = clean.toLowerCase();
  const first = terms
    .map((term) => lower.indexOf(term.toLowerCase()))
    .filter((index) => index >= 0)
    .sort((a, b) => a - b)[0];
  const start = first === undefined ? 0 : Math.max(0, first - Math.floor(maxLength / 3));
  const end = Math.min(clean.length, start + maxLength);
  return `${start > 0 ? "…" : ""}${clean.slice(start, end).trim()}${end < clean.length ? "…" : ""}`;
}
