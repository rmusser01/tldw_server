import { act, renderHook, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useNotesExport, type UseNotesExportDeps } from "../useNotesExport";
import { bgRequest } from "@/services/background-proxy";
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer";
import { useAnnouncingMessage } from "@/hooks/useAntdMessage";

vi.mock("@/services/background-proxy", () => ({ bgRequest: vi.fn() }));

let exported: Blob;
// Larger than one export page, so tags must survive every page.
const LIBRARY_SIZE = 150;
beforeEach(() => {
  vi.spyOn(URL, "createObjectURL").mockImplementation((blob) => {
    exported = blob as Blob;
    return "blob:notes";
  });
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  // Mirrors list_notes: limit/offset paging, pagination.total, and keywords
  // only when include_keywords=true.
  vi.mocked(bgRequest).mockImplementation(async ({ path }) => {
    const query = new URL(String(path), "https://notes.test").searchParams;
    const limit = Number(query.get("limit") ?? 100);
    const offset = Number(query.get("offset") ?? 0);
    const ids = Array.from({ length: LIBRARY_SIZE }, (_, index) => index + 1);
    const items = ids.slice(offset, offset + limit).map((id) => ({
      id,
      title: `Note ${id}`,
      content: "Body",
      ...(query.get("include_keywords") === "true"
        ? { keywords: [`tag-${id}`] }
        : {}),
    }));
    return { items, pagination: { limit, offset, total: LIBRARY_SIZE } };
  });
});
afterEach(() => vi.restoreAllMocks());

const deps = (): UseNotesExportDeps => ({
  message: {
    info: vi.fn(),
    success: vi.fn(),
    warning: vi.fn(),
    error: vi.fn(),
  } as unknown as UseNotesExportDeps["message"],
  confirmDanger: vi.fn(async () => true),
  t: (key) => key,
  listMode: "active",
  query: "",
  effectiveKeywordTokens: [],
  total: LIBRARY_SIZE,
  filteredCount: LIBRARY_SIZE,
  hasActiveFilters: false,
  selectedBulkNotes: [],
  fetchFilteredNotesRaw: vi.fn(),
  selectedId: null,
  title: "",
  content: "",
  editorKeywords: [],
});

it("retains linked tags on every page of an unfiltered JSON export", async () => {
  const { result } = renderHook(() => useNotesExport(deps()));
  await act(async () => {
    await result.current.exportAllJSON();
  });
  expect(
    JSON.parse(await exported.text()).map(
      (note: { keywords: string[] }) => note.keywords,
    ),
  ).toEqual(
    Array.from({ length: LIBRARY_SIZE }, (_, index) => [`tag-${index + 1}`]),
  );
});

it("retains linked tags in filtered JSON exports", async () => {
  const options = deps();
  options.query = "Body";
  options.hasActiveFilters = true;
  options.fetchFilteredNotesRaw = vi.fn(async () => ({
    items: [
      { id: 1, title: "Note", content: "Body", keywords: ["filtered-tag"] },
    ],
    total: 1,
  }));
  const { result } = renderHook(() => useNotesExport(options));
  await act(async () => {
    await result.current.exportAllJSON();
  });
  expect(JSON.parse(await exported.text())[0].keywords).toEqual([
    "filtered-tag",
  ]);
});

it.each(["active", "deleted"])("exports the %s independent head for filtered and selected notes", async (state) => {
  const history = { origin: "knowledge_qa", question: "Q" }
  const marker = `<!-- tldw-knowledge:v1:${encodeURIComponent(JSON.stringify(history))} -->`
  const note = { id: "n", title: "T", content: state === "active" ? "Edited" : `Edited\n\n${marker}`, keywords: [],
    knowledge_provenance_state: state, knowledge_provenance: state === "active" ? history : null,
  }
  const options = { ...deps(), query: "Edited", hasActiveFilters: true, fetchFilteredNotesRaw: async () => ({ items: [note], total: 1 }), selectedBulkNotes: [note] }
  const { result } = renderHook(() => useNotesExport(options))
  await act(async () => { await result.current.exportAllJSON() })
  expect(JSON.parse(await exported.text())[0].content.includes("tldw-knowledge:v1:")).toBe(state === "active")
  act(() => { result.current.exportSelectedBulk() })
  expect((await exported.text()).includes("tldw-knowledge:v1:")).toBe(state === "active")
})

const renderCopy = (writeText?: (value: string) => Promise<void>) => {
  vi.stubGlobal("navigator", Object.create(navigator, {
    clipboard: { value: writeText ? { writeText } : undefined }
  }));
  const options = deps();
  const hook = renderHook(
    (selectedId: number) => useNotesExport({
      ...options,
      message: useAnnouncingMessage(options.message),
      t: (key, opts) => opts?.defaultValue ?? key,
      selectedId,
      title: "Field notes",
      content: "Body",
      editorKeywords: ["research"]
    }),
    { initialProps: 1, wrapper: LiveAnnouncer }
  );
  return { ...hook, message: options.message };
};

afterEach(() => vi.unstubAllGlobals());

it("announces a tagged Markdown copy only after the write succeeds", async () => {
  let finish!: () => void;
  const write = vi.fn(() => new Promise<void>(resolve => { finish = resolve; }));
  const { result } = renderCopy(write);
  const pending = result.current.copySelected("markdown");
  expect(write).toHaveBeenCalledWith(expect.stringContaining('  - "research"\n---\n\n# Field notes\n\nBody'));
  const polite = screen.getByTestId("live-announcer-polite");
  expect(polite).toBeEmptyDOMElement();
  await act(async () => { finish(); await pending; });
  expect(polite).toHaveTextContent("Copied note as Markdown.");
});

it.each(["content", "markdown"] as const)("explains recovery for %s without private errors", async mode => {
  const { result } = renderCopy(mode === "content" ? undefined : async () => {
    throw new Error("private detail");
  });
  await act(() => result.current.copySelected(mode));
  const alert = screen.getByTestId("live-announcer-assertive");
  expect(alert).toHaveTextContent(mode === "content" ? "Select the text" : "Export");
  expect(alert).not.toHaveTextContent("private detail");
  expect(screen.getByTestId("live-announcer-polite")).toBeEmptyDOMElement();
});

it.each(["new copy", "note change", "unmount"])("suppresses a late copy failure after %s", async change => {
  let fail!: () => void;
  const write = vi.fn(async () => {}).mockImplementationOnce(
    () => new Promise<void>((_, reject) => { fail = () => reject(new Error("late")); })
  );
  const { result, rerender, unmount, message } = renderCopy(write);
  const alert = screen.getByTestId("live-announcer-assertive");
  const pending = result.current.copySelected("markdown");
  if (change === "note change") rerender(2);
  if (change === "unmount") unmount();
  if (change === "new copy") {
    await act(() => result.current.copySelected("content"));
    expect(write).toHaveBeenLastCalledWith("Body");
    expect(screen.getByTestId("live-announcer-polite")).toHaveTextContent("Copied note content.");
  }
  await act(async () => { fail(); await pending; });
  expect(message.error).not.toHaveBeenCalled();
  expect(alert).toBeEmptyDOMElement();
});
