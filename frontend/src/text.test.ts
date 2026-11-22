import { describe, expect, it } from "vitest";

import { excerpt, highlight, queryTerms, splitCitations } from "./text";

describe("queryTerms", () => {
  it("drops short and filler words and de-duplicates", () => {
    expect(queryTerms("can you send me my OS notes on deadlocks deadlocks")).toEqual(["notes", "deadlocks"]);
  });

  it("keeps non-English words", () => {
    expect(queryTerms("GAN wala lecture bhej do")).toEqual(["gan", "wala", "lecture", "bhej"]);
  });
});

describe("highlight", () => {
  it("marks matches case-insensitively and keeps the original text", () => {
    const segments = highlight("Deadlock occurs when DEADLOCK conditions hold", ["deadlock"]);
    expect(segments.map((segment) => segment.value).join("")).toBe("Deadlock occurs when DEADLOCK conditions hold");
    expect(segments.filter((segment) => segment.kind === "match").map((segment) => segment.value)).toEqual([
      "Deadlock",
      "DEADLOCK",
    ]);
  });

  it("escapes regex characters in terms", () => {
    expect(() => highlight("c++ notes", ["c++"])).not.toThrow();
  });

  it("returns the text untouched with no terms", () => {
    expect(highlight("plain", [])).toEqual([{ kind: "text", value: "plain" }]);
  });
});

describe("splitCitations", () => {
  it("separates text and citation markers", () => {
    expect(splitCitations("Deadlock needs circular wait [1] and mutual exclusion [2].")).toEqual([
      { kind: "text", value: "Deadlock needs circular wait " },
      { kind: "cite", index: 1 },
      { kind: "text", value: " and mutual exclusion " },
      { kind: "cite", index: 2 },
      { kind: "text", value: "." },
    ]);
  });

  it("expands grouped citations", () => {
    expect(splitCitations("Both [1, 3]")).toEqual([
      { kind: "text", value: "Both " },
      { kind: "cite", index: 1 },
      { kind: "cite", index: 3 },
    ]);
  });

  it("leaves answers without citations alone", () => {
    expect(splitCitations("I could not find an answer in your documents.")).toEqual([
      { kind: "text", value: "I could not find an answer in your documents." },
    ]);
  });
});

describe("excerpt", () => {
  it("returns short passages unchanged", () => {
    expect(excerpt("short   text", ["text"])).toBe("short text");
  });

  it("centres long passages on the first match", () => {
    const text = `${"filler ".repeat(100)}deadlock appears here ${"tail ".repeat(100)}`;
    const result = excerpt(text, ["deadlock"], 120);
    expect(result).toContain("deadlock");
    expect(result.startsWith("…")).toBe(true);
    expect(result.endsWith("…")).toBe(true);
  });
});
