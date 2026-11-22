import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import App from "./App";
import type { Capabilities, SearchResponse, Status } from "./api";

function status(capabilities: Partial<Capabilities> = {}): Status {
  return {
    documents: 98,
    chunks: 1085,
    roots: ["D:/corpus"],
    available_conditions: ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_rerank"],
    capabilities: {
      dense_retrieval: true,
      reranking: true,
      voice_queries: true,
      live_transcription: true,
      answer_generation: false,
      spoken_answers: false,
      ...capabilities,
    },
  };
}

const SEARCH: SearchResponse = {
  query: "deadlock notes",
  condition: "hybrid_rerank",
  hits: [
    {
      doc_id: "d1",
      rank: 1,
      score: 4.2,
      path: "D:/corpus/os/deadlock.pdf",
      filename: "deadlock.pdf",
      filetype: "pdf",
      supporting_passage: {
        chunk_id: "c1",
        text: "A deadlock requires circular wait.",
        page_number: 3,
        start_offset: 0,
        end_offset: 34,
      },
    },
    {
      doc_id: "d2",
      rank: 2,
      score: 1.1,
      path: "D:/corpus/os/paging.pptx",
      filename: "paging.pptx",
      filetype: "pptx",
      supporting_passage: {
        chunk_id: "c2",
        text: "Paging and page faults.",
        page_number: 7,
        start_offset: 0,
        end_offset: 23,
      },
    },
  ],
};

/** Route fetch calls by path, recording the bodies the app sent. */
function mockApi(routes: Record<string, unknown>) {
  const calls: { path: string; body: unknown }[] = [];
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const path = typeof input === "string" ? input : (input as Request).url;
    calls.push({ path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    if (!(path in routes)) return new Response(JSON.stringify({ detail: "not found" }), { status: 404 });
    return new Response(JSON.stringify(routes[path]), { status: 200 });
  });
  return calls;
}

describe("App", () => {
  it("shows the Jarvis orb and loads system status", async () => {
    mockApi({ "/status": status() });
    render(<App />);

    expect(screen.getByRole("img", { name: /jarvis is ready/i })).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: /speak your query/i })).toBeInTheDocument();
  });

  it("hides the mic when live transcription is unavailable", async () => {
    const calls = mockApi({ "/status": status({ live_transcription: false }) });
    render(<App />);

    await waitFor(() => expect(calls.some((call) => call.path === "/status")).toBe(true));
    expect(screen.queryByRole("button", { name: /speak your query/i })).not.toBeInTheDocument();
  });

  it("searches and renders animated result cards with highlights", async () => {
    const calls = mockApi({ "/status": status(), "/search": SEARCH });
    render(<App />);
    await screen.findByRole("button", { name: /speak your query/i });

    fireEvent.change(screen.getByLabelText(/search query/i), { target: { value: "deadlock notes" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    expect(await screen.findByText("deadlock.pdf")).toBeInTheDocument();
    expect(screen.getByText("paging.pptx")).toBeInTheDocument();
    expect(screen.getByText(/page 3/)).toBeInTheDocument();
    expect(screen.getByText(/slide 7/)).toBeInTheDocument();
    expect(document.querySelector("mark")?.textContent?.toLowerCase()).toBe("deadlock");

    const search = calls.find((call) => call.path === "/search");
    expect(search?.body).toMatchObject({ query: "deadlock notes", k: 10 });
    // No filters were set, so none are sent (§6).
    expect((search?.body as { filters?: unknown }).filters).toBeUndefined();
  });

  it("asks Jarvis for an answer over the top passages when a model is configured", async () => {
    const calls = mockApi({
      "/status": status({ answer_generation: true }),
      "/search": SEARCH,
      "/answer": {
        answer: "Deadlock needs circular wait [1].",
        citations: ["c1", "c2"],
        model: "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        refused: false,
        grounded: true,
      },
    });
    render(<App />);
    await screen.findByRole("button", { name: /speak your query/i });

    fireEvent.change(screen.getByLabelText(/search query/i), { target: { value: "deadlock notes" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    const citation = await screen.findByRole("button", { name: "1" }, { timeout: 3000 });
    expect(screen.getByText("qwen2.5-1.5b-instruct-q4_k_m.gguf")).toBeInTheDocument();
    expect(calls.find((call) => call.path === "/answer")?.body).toEqual({
      query: "deadlock notes",
      chunk_ids: ["c1", "c2"],
    });

    fireEvent.click(citation);
    expect(screen.getByText("deadlock.pdf").closest(".card")).toHaveClass("card--focused");
  });

  it("holds back an uncited answer behind a warning", async () => {
    const calls = mockApi({
      "/status": status({ answer_generation: true, spoken_answers: true }),
      "/search": SEARCH,
      "/answer": {
        answer: "The four conditions for deadlock are mutual exclusion and others.",
        citations: ["c1", "c2"],
        model: "qwen",
        refused: false,
        grounded: false,
      },
    });
    localStorage.setItem("jarvis.settings", JSON.stringify({ autoSpeak: true }));
    render(<App />);
    await screen.findByRole("button", { name: /speak your query/i });

    fireEvent.change(screen.getByLabelText(/search query/i), { target: { value: "deadlock" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    expect(await screen.findByText(/couldn't find this in your documents/i)).toBeInTheDocument();
    expect(screen.queryByText(/four conditions for deadlock/i)).not.toBeInTheDocument();
    expect(document.querySelectorAll(".card--cited")).toHaveLength(0);
    // Never read aloud automatically, even with auto-speak on.
    expect(calls.some((call) => call.path === "/speak")).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: /show the uncited reply/i }));
    expect(await screen.findByText(/not from your files/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /read aloud/i })).not.toBeInTheDocument();
  });

  it("does not request an answer when no model is configured", async () => {
    const calls = mockApi({ "/status": status(), "/search": SEARCH });
    render(<App />);
    await screen.findByRole("button", { name: /speak your query/i });

    fireEvent.change(screen.getByLabelText(/search query/i), { target: { value: "deadlock" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    await screen.findByText("deadlock.pdf");
    expect(calls.some((call) => call.path === "/answer")).toBe(false);
  });

  it("explains an API error instead of failing silently", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    render(<App />);

    expect(await screen.findByText(/can't reach the voicefind api/i)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /jarvis hit a problem/i })).toBeInTheDocument();
  });

  it("runs a deep-linked search from ?q=", async () => {
    window.history.pushState({}, "", "/app/?q=deadlock%20notes");
    const calls = mockApi({ "/status": status(), "/search": SEARCH });
    render(<App />);

    expect(await screen.findByText("deadlock.pdf")).toBeInTheDocument();
    expect(screen.getByLabelText(/search query/i)).toHaveValue("deadlock notes");
    expect(calls.filter((call) => call.path === "/search")).toHaveLength(1);
    window.history.pushState({}, "", "/app/");
  });

  it("shows a helpful empty state", async () => {
    mockApi({ "/status": status(), "/search": { ...SEARCH, hits: [] } });
    render(<App />);
    await screen.findByRole("button", { name: /speak your query/i });

    fireEvent.change(screen.getByLabelText(/search query/i), { target: { value: "zzz" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    expect(await screen.findByText(/filenames aren't searched/i)).toBeInTheDocument();
  });
});
