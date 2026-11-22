// Typed client for the VoiceFind API. Same-origin paths: FastAPI serves this app in
// production, and Vite proxies these routes in development.

export type Condition = "bm25_only" | "dense_only" | "hybrid_rrf" | "hybrid_rerank";

export interface Capabilities {
  dense_retrieval: boolean;
  reranking: boolean;
  voice_queries: boolean;
  live_transcription: boolean;
  answer_generation: boolean;
  spoken_answers: boolean;
}

export interface Status {
  documents: number;
  chunks: number;
  capabilities: Capabilities;
  available_conditions: Condition[];
  roots: string[];
}

export interface Passage {
  chunk_id: string;
  text: string;
  page_number: number | null;
  start_offset: number;
  end_offset: number;
}

export interface Hit {
  doc_id: string;
  rank: number;
  score: number;
  path: string;
  filename: string;
  filetype: string;
  supporting_passage: Passage;
}

export interface SearchResponse {
  query: string;
  condition: Condition;
  hits: Hit[];
}

export interface Filters {
  file_type?: string;
  filename_pattern?: string;
  folder_prefix?: string;
}

export interface AnswerResponse {
  answer: string | null;
  citations: string[];
  model: string | null;
  refused: boolean;
  /** False when the model cited none of the passages: the text may not come from the files. */
  grounded: boolean;
}

export interface IndexReport {
  indexed: number;
  unchanged: number;
  deleted: number;
  skipped_ocr: number;
  chunks: number;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError("Can't reach the VoiceFind API. Is it running on port 8000?");
  }
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      if (body && typeof body.detail === "string") detail = body.detail;
    } catch {
      /* non-JSON error body: keep the status line */
    }
    throw new ApiError(detail, response.status);
  }
  return response.json() as Promise<T>;
}

function post<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export const api = {
  status: () => request<Status>("/status"),
  reindex: () => post<IndexReport>("/index", {}),

  search: (query: string, options: { condition?: Condition; k?: number; filters?: Filters }) =>
    post<SearchResponse>("/search", {
      query,
      condition: options.condition,
      k: options.k,
      // An empty filter object would still count as "filtering on" server-side (§6).
      filters: options.filters && Object.keys(options.filters).length ? options.filters : undefined,
    }),

  answer: (query: string, chunkIds: string[]) =>
    post<AnswerResponse>("/answer", { query, chunk_ids: chunkIds }),

  async speak(text: string): Promise<Blob> {
    let response: Response;
    try {
      response = await fetch("/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
    } catch {
      throw new ApiError("Can't reach the VoiceFind API.");
    }
    if (!response.ok) throw new ApiError(`Speech failed (HTTP ${response.status})`, response.status);
    return response.blob();
  },
};

export function liveTranscriptionUrl(): string {
  const scheme = window.location.protocol === "https:" ? "wss" : "ws";
  return `${scheme}://${window.location.host}/ws/transcribe`;
}

export const CONDITION_LABELS: Record<Condition, string> = {
  bm25_only: "Keyword (BM25)",
  dense_only: "Semantic (dense)",
  hybrid_rrf: "Hybrid",
  hybrid_rerank: "Hybrid + rerank",
};
