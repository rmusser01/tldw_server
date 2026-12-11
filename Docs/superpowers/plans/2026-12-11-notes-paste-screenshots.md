# Notes: Paste Screenshots + Show Attached Images — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Note-attachment images display in rendered markdown, and pasting screenshots into the /notes editor uploads them and inserts them at the cursor.

**Architecture:** The shared `Markdown` image renderer recognises strict note-attachment paths and loads them through `bgRequest` into cached blob URLs, generalising the existing `ManagedMarkdownImage`. In `NotesManagerPage`, the Attach handler's upload loop becomes one `insertAttachments(files, source)` routine that inserts a plain-text placeholder, uploads, and then swaps the placeholder in the *latest* content. The file input and both paste handlers call it.

**Tech Stack:** React 18 + TypeScript, react-markdown, Vitest + Testing Library (jsdom), `bgRequest` from `@/services/background-proxy`.

**Spec:** `docs/superpowers/specs/2026-12-11-notes-paste-screenshots-design.md`

## Global Constraints

- Frontend only. No backend changes.
- Work in a fresh worktree off `dev` (branch `feat/notes-paste-screenshots`), not on `feat/notes-ux-remediation-adr-142`.
- Run tests from `apps/packages/ui`: `npx vitest run <file> --no-file-parallelism`. If imports fail to resolve in the worktree, run `bun install` in `apps/`, then `git restore apps/bun.lock apps/packages/ui/node_modules` before committing.
- The authenticated fetch is GET-only and only for paths accepted by `parseNoteAttachmentPath`.
- Object-URL revoke grace period: `30_000` ms.
- Placeholder format: `[Uploading image… #<id>]`, where `<id>` is 6 lowercase base-36 chars.
- Screenshot name format: `screenshot-YYYYMMDD-HHMMSS.<ext>` (local time), with `-2`, `-3`… for the 2nd and later files in one paste. Hyphens only.
- An image paste means: `clipboardData.files` contains ≥1 `image/*` file **and** `clipboardData.getData('text/plain').trim()` is empty.
- User-facing strings go through `t('option:notesSearch.<key>', { defaultValue })`, like the surrounding code.

## Review Focus

1. **Pasting from a spreadsheet or Word (image + text on the clipboard):** must paste text, not upload a picture. Test: Task 3 `isImagePaste` + Task 4 "pastes text when clipboard has image and text".
2. **Typing during an upload:** the typed text must survive when the image is inserted. Test: Task 4 "keeps text typed while the upload is in flight".
3. **Crafted image src in note text** (`/api/v1/notes/1/attachments/..%2F..%2Fusers`, absolute URLs, other `/api/v1` paths): must not trigger an authenticated request. Test: Task 1 rejection table + Task 2 "does not fetch non-attachment paths".
4. **Typing in split view with images present:** must not refetch each image per keystroke. Test: Task 1 "re-acquire within grace period reuses the URL".
5. **Upload fails (offline, 413, unsupported type):** the placeholder disappears and the server's reason is shown. Test: Task 4 "removes the placeholder and shows the server detail on failure".

---

### Task 1: Note-attachment path matcher + object-URL cache

**Files:**
- Create: `apps/packages/ui/src/services/note-attachment-images.ts`
- Test: `apps/packages/ui/src/services/__tests__/note-attachment-images.test.ts`

**Interfaces:**
- Produces:
  - `parseNoteAttachmentPath(src: string): string | null` returns `src` unchanged when it is a valid note-attachment path, otherwise `null`.
  - `acquireNoteAttachmentObjectUrl(path: string): Promise<string>`
  - `releaseNoteAttachmentObjectUrl(path: string): void`
  - `NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS = 30_000`
  - `clearNoteAttachmentObjectUrlCache(): void` revokes everything and clears pending timers. It mirrors `clearFlashcardAssetObjectUrlCache` and is used in test `beforeEach`.

- [ ] **Step 1: Write the failing tests**

```ts
describe("parseNoteAttachmentPath", () => {
  it.each([
    "/api/v1/notes/22/attachments/diagram.png",
    "/api/v1/notes/abc-uuid/attachments/screenshot-20261211-143022.png",
    "/api/v1/notes/22/attachments/my%20shot.png",
    "/api/v1/notes/22/attachments/a.png?dataset_id=ds-1",
  ])("accepts %s", (src) => expect(parseNoteAttachmentPath(src)).toBe(src))

  it.each([
    "https://evil.test/api/v1/notes/22/attachments/a.png",
    "//evil.test/api/v1/notes/22/attachments/a.png",
    "/api/v1/users/me",
    "/api/v1/notes/22/attachments/",
    "/api/v1/notes/22/attachments/a.png/extra",
    "/api/v1/notes/../attachments/a.png",
    "/api/v1/notes/22/attachments/..",
    "/api/v1/notes/22/attachments/%2e%2e",
    "/api/v1/notes/22/attachments/..%2F..%2Fusers",
    "/api/v1/notes/22/attachments/a%5Cb.png",
    "/api/v1/notes/22/attachments/a.png?other=1",
    "/api/v1/notes/22/attachments/a.png#x",
    "/api/v1/notes/22/attachments/%E0%A4%A", // malformed encoding
  ])("rejects %s", (src) => expect(parseNoteAttachmentPath(src)).toBeNull())
})

describe("note attachment object URL cache", () => {
  const acquire = acquireNoteAttachmentObjectUrl, release = releaseNoteAttachmentObjectUrl
  const P = "/api/v1/notes/22/attachments/a.png"
  // beforeEach: clearNoteAttachmentObjectUrlCache(); vi.clearAllMocks()
  // mock bgRequest -> { ok: true, status: 200, data: new ArrayBuffer(3), headers: { "content-type": "image/png" } }
  // stub URL.createObjectURL -> "blob:1", "blob:2", ...; URL.revokeObjectURL = vi.fn(); vi.useFakeTimers()
  it("fetches once per path with GET + arrayBuffer", async () => {
    const [a, b] = await Promise.all([acquire(P), acquire(P)])
    expect(a).toBe(b)
    expect(bgRequest).toHaveBeenCalledTimes(1)
    expect(bgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: P, method: "GET", responseType: "arrayBuffer", returnResponse: true }))
  })
  it("re-acquire within grace period reuses the URL", async () => {
    const url = await acquire(P); release(P)
    vi.advanceTimersByTime(NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS - 1)
    expect(await acquire(P)).toBe(url)
    expect(bgRequest).toHaveBeenCalledTimes(1)
    expect(URL.revokeObjectURL).not.toHaveBeenCalled()
  })
  it("revokes after the grace period once unreferenced", async () => {
    const url = await acquire(P); release(P)
    vi.advanceTimersByTime(NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS)
    expect(URL.revokeObjectURL).toHaveBeenCalledWith(url)
  })
  it("rejects and evicts on a non-ok response, so a later acquire retries", async () => {
    bgRequest.mockResolvedValueOnce({ ok: false, status: 404, error: "Attachment not found" })
    await expect(acquire(P)).rejects.toThrow("Attachment not found")
    await acquire(P)
    expect(bgRequest).toHaveBeenCalledTimes(2)
  })
  it("refuses paths the matcher rejects without calling bgRequest", async () => {
    await expect(acquire("/api/v1/users/me")).rejects.toThrow()
    expect(bgRequest).not.toHaveBeenCalled()
  })
})
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `npx vitest run src/services/__tests__/note-attachment-images.test.ts --no-file-parallelism`
Expected: FAIL, module not found.

- [ ] **Step 3: Implement `services/note-attachment-images.ts`**

Matcher:
- regex `^\/api\/v1\/notes\/([^/?#]+)\/attachments\/([^/?#]+)(\?dataset_id=[^&#]*)?$`;
- `decodeURIComponent` each segment inside a try/catch (throws → `null`);
- reject a decoded segment that is `.` or `..` or contains `/` or `\`.

Cache: copy the ref-count shape from `services/flashcard-assets.ts` (`acquireFlashcardAssetObjectUrl` / `releaseFlashcardAssetObjectUrl`), with these changes:
- the key is the path;
- release at refCount 0 schedules `setTimeout(revoke+delete, NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS)`, and a re-acquire clears that timer;
- `acquire` throws `Error("Not a note attachment path")` when the matcher returns null;
- a non-ok response throws `Error(response.error || \`Attachment fetch failed: ${status}\`)`.

- [ ] **Step 4: Run the tests and confirm they pass**

Same command. Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add apps/packages/ui/src/services/note-attachment-images.ts apps/packages/ui/src/services/__tests__/note-attachment-images.test.ts
git commit -m "feat(notes): authenticated note-attachment image loader with strict path match"
```

---

### Task 2: Render note-attachment images in `Markdown`

**Files:**
- Modify: `apps/packages/ui/src/components/Common/ManagedMarkdownImage.tsx`
- Modify: `apps/packages/ui/src/components/Common/Markdown.tsx` (`img` renderer, ~line 686)
- Test: `apps/packages/ui/src/components/Common/__tests__/Markdown.note-attachment-image.test.tsx`
- Existing test that must still pass: `Markdown.flashcard-asset-image.test.tsx`

**Interfaces:**
- Consumes: Task 1 `parseNoteAttachmentPath`, `acquireNoteAttachmentObjectUrl`, `releaseNoteAttachmentObjectUrl`.
- Produces: `ManagedMarkdownImage` gains two optional props, `acquire?: (key: string) => Promise<string>` and `release?: (key: string) => void`. They default to the flashcard functions, so the existing call keeps working unchanged. The prop `assetUuid` is renamed to `assetKey`; `Markdown.tsx` is the only caller. The error text becomes `Image unavailable: ${alt || "image"}`.

- [ ] **Step 1: Write the failing tests** (mock `@/services/note-attachment-images` with `vi.hoisted`, following the pattern in `Markdown.flashcard-asset-image.test.tsx`)

```tsx
it("renders note attachment images via authenticated object URLs", async () => {
  acquire.mockResolvedValue("blob:note-1")
  const { unmount } = render(<Markdown message="![shot](/api/v1/notes/22/attachments/shot.png)" />)
  expect(await screen.findByRole("img", { name: "shot" })).toHaveAttribute("src", "blob:note-1")
  expect(acquire).toHaveBeenCalledWith("/api/v1/notes/22/attachments/shot.png")
  unmount()
  expect(release).toHaveBeenCalledWith("/api/v1/notes/22/attachments/shot.png")
})
it("shows alt text when the attachment cannot be loaded", async () => {
  acquire.mockRejectedValue(new Error("404"))
  render(<Markdown message="![shot](/api/v1/notes/22/attachments/shot.png)" />)
  await waitFor(() => expect(screen.getByText("Image unavailable: shot")).toBeInTheDocument())
})
it("does not fetch non-attachment relative paths", () => {
  render(<Markdown message="![x](/api/v1/users/me)" />)
  expect(acquire).not.toHaveBeenCalled()
  expect(screen.getByRole("img", { name: "x" })).toHaveAttribute("src", "/api/v1/users/me")
})
```

The mock's `parseNoteAttachmentPath` should delegate to the real implementation (`vi.importActual`), so the third test exercises the real matcher.

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `npx vitest run src/components/Common/__tests__/Markdown.note-attachment-image.test.tsx --no-file-parallelism`
Expected: the first two FAIL (a plain `<img>` with the raw src).

- [ ] **Step 3: Implement**

In the `img` renderer, after the managed-asset branch and before the external check: if `parseNoteAttachmentPath(resolvedSrc)` matches, return `<ManagedMarkdownImage assetKey={path} alt={alt || ""} acquire={acquireNoteAttachmentObjectUrl} release={releaseNoteAttachmentObjectUrl} />`. Add `acquire` and `release` to `ManagedMarkdownImage`'s effect dependencies.

- [ ] **Step 4: Run both Markdown image test files and confirm they pass**

Run: `npx vitest run src/components/Common/__tests__/Markdown.note-attachment-image.test.tsx src/components/Common/__tests__/Markdown.flashcard-asset-image.test.tsx --no-file-parallelism`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add apps/packages/ui/src/components/Common/ManagedMarkdownImage.tsx apps/packages/ui/src/components/Common/Markdown.tsx apps/packages/ui/src/components/Common/__tests__/Markdown.note-attachment-image.test.tsx
git commit -m "fix(notes): show attached note images in rendered markdown"
```

---

### Task 3: Pure paste helpers

**Files:**
- Create: `apps/packages/ui/src/components/Notes/notes-image-paste.ts`
- Test: `apps/packages/ui/src/components/Notes/__tests__/notes-image-paste.test.ts`

**Interfaces:**
- Produces:
  - `getPastedImageFiles(data: DataTransfer | null): File[]` returns the `image/*` files when `isImagePaste`, else `[]`.
  - `screenshotFileName(file: File, now: Date, index: number): string` with index 0-based. It returns `file.name` unchanged unless the name is empty or matches `/^image\.(png|jpe?g|gif|webp|bmp)$/i` (the generic clipboard name). The extension comes from `file.type` (`image/jpeg` → `jpg`), falling back to `png`.
  - `makeUploadPlaceholder(): string` returns `[Uploading image… #xxxxxx]`.
  - `replacePlaceholder(content: string, placeholder: string, replacement: string): string | null` returns `null` when the placeholder isn't in `content`. An empty `replacement` also removes one adjacent `\n` so no blank line is left.

- [ ] **Step 1: Write the failing tests**

```ts
const dt = (files: File[], text = "") => ({ files, getData: (t: string) => (t === "text/plain" ? text : "") }) as unknown as DataTransfer
const png = new File(["x"], "image.png", { type: "image/png" })

it("image-only clipboard → files", () => expect(getPastedImageFiles(dt([png]))).toEqual([png]))
it("image + text (spreadsheet copy) → none", () => expect(getPastedImageFiles(dt([png], "A1\tB1"))).toEqual([]))
it("whitespace-only text still counts as image paste", () => expect(getPastedImageFiles(dt([png], "  \n"))).toEqual([png]))
it("non-image files are ignored", () => expect(getPastedImageFiles(dt([new File(["x"], "a.pdf", { type: "application/pdf" })]))).toEqual([]))
it("null clipboard → none", () => expect(getPastedImageFiles(null)).toEqual([]))

const now = new Date(2026, 11, 11, 14, 30, 22)
it("renames generic clipboard images", () => expect(screenshotFileName(png, now, 0)).toBe("screenshot-20261211-143022.png"))
it("suffixes later files in one paste", () => expect(screenshotFileName(png, now, 1)).toBe("screenshot-20261211-143022-2.png"))
it("uses the mime type for the extension", () =>
  expect(screenshotFileName(new File(["x"], "image.png", { type: "image/jpeg" }), now, 0)).toBe("screenshot-20261211-143022.jpg"))
it("keeps real file names", () =>
  expect(screenshotFileName(new File(["x"], "diagram.png", { type: "image/png" }), now, 0)).toBe("diagram.png"))

it("placeholder shape", () => expect(makeUploadPlaceholder()).toMatch(/^\[Uploading image… #[a-z0-9]{6}\]$/))
it("placeholders are unique", () => expect(makeUploadPlaceholder()).not.toBe(makeUploadPlaceholder()))
it("replaces the placeholder", () => expect(replacePlaceholder("a [P] b", "[P]", "![x](u)")).toBe("a ![x](u) b"))
it("removes the placeholder line", () => expect(replacePlaceholder("a\n[P]\nb", "[P]", "")).toBe("a\nb"))
it("null when the placeholder is gone", () => expect(replacePlaceholder("a b", "[P]", "x")).toBeNull())
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `npx vitest run src/components/Notes/__tests__/notes-image-paste.test.ts --no-file-parallelism`
Expected: FAIL, module not found.

- [ ] **Step 3: Implement the four functions.** The placeholder id is `Math.random().toString(36).slice(2, 8).padEnd(6, "0")`.

- [ ] **Step 4: Run the tests and confirm they pass**

- [ ] **Step 5: Commit**

```bash
git add apps/packages/ui/src/components/Notes/notes-image-paste.ts apps/packages/ui/src/components/Notes/__tests__/notes-image-paste.test.ts
git commit -m "feat(notes): clipboard image detection, screenshot naming, upload placeholders"
```

---

### Task 4: Paste-to-upload with placeholders (and fix Attach's stale-content bug)

**Files:**
- Modify: `apps/packages/ui/src/components/Notes/hooks/useNotesEditorState.tsx`: add `contentRef` and `selectedIdRef` to the returned object's `// refs` block (~line 3424). Both refs already exist (lines 318, 499).
- Modify: `apps/packages/ui/src/components/Notes/NotesManagerPage.tsx`: `openAttachmentPicker` / `handleAttachmentInputChange` (~2306–2385), `handleWysiwygPaste` (~2452), and the props passed to `NotesEditorPane` (~3573).
- Modify: `apps/packages/ui/src/components/Notes/NotesEditorPane.tsx`: add the prop `handleMarkdownPaste: (event: React.ClipboardEvent<HTMLTextAreaElement>) => void` next to `handleWysiwygPaste` (~324, ~528) and set `onPaste={handleMarkdownPaste}` on **both** markdown `<textarea>`s (~1704 and ~1860).
- Test: `apps/packages/ui/src/components/Notes/__tests__/NotesManagerPage.paste-images.test.tsx`. Copy the mocks, `renderPage` and the `mockBgRequest` routing from `NotesManagerPage.stage4.revision-attachments.test.tsx`.
- Existing tests that must still pass: `NotesManagerPage.stage4.revision-attachments.test.tsx` (Attach inserts `![diagram.png](/api/v1/notes/22/attachments/diagram.png)` at the cursor).

**Interfaces:**
- Consumes: Task 3 `getPastedImageFiles`, `screenshotFileName`, `makeUploadPlaceholder`, `replacePlaceholder`; existing `toAttachmentMarkdown`, `markdownToWysiwygHtml`, `ed.saveNote`.
- Produces (inside `NotesManagerPage`): `insertAttachments(files: File[], source: 'picker' | 'paste'): Promise<void>`.

**Behaviour of `insertAttachments`:**
1. If `editorDisabled` or there are no files, return.
2. Build one placeholder per file: `makeUploadPlaceholder()`, joined with `\n`.
3. Insert the placeholder block at the cursor.
   - Markdown mode: focus `ed.contentTextareaRef.current` and call `document.execCommand('insertText', false, block)`. If that returns false or isn't a function, splice it into `ed.contentRef.current` at `selectionStart`/`selectionEnd` and call `ed.setContentDirty`.
   - WYSIWYG mode: `execCommand('insertText')` into the focused rich editor. Fallback: append it to the end of the content and re-render via `ed.replaceWysiwygHtml(markdownToWysiwygHtml(next))` + `ed.setWysiwygSessionDirty(true)`, as the current code does.
4. If `ed.selectedIdRef.current == null`, call `await ed.saveNote({ showSuccessMessage: false })`.
   - If it returns false or the id is still null: remove the placeholders, show the existing `attachmentSaveFirstWarning` and return.
   - `openAttachmentPicker` no longer warns for unsaved notes. The save happens here, after the files are picked.
5. Capture `noteId`. Upload the files sequentially, with the existing `FormData` POST to `/api/v1/notes/{id}/attachments`. For paste uploads, append the file as `formData.append('file', file, screenshotFileName(file, now, i))`.
6. After each upload, apply the swap to the latest content: `replacePlaceholder(ed.contentRef.current, placeholder_i, markdown_or_empty)`.
   - If the result is non-null and `ed.selectedIdRef.current` still equals `noteId`: call `ed.setContentDirty(next)`, and in WYSIWYG mode also re-render the editor HTML (step 3).
   - If the result is null: count the file as "uploaded, not inserted".
7. Messages:
   - success: the existing `attachmentUploadSuccess`;
   - partial: the existing `attachmentUploadPartial`;
   - for any "uploaded, not inserted" files, a new info message `attachmentUploadedNotInserted`, default `'Uploaded {{count}} image(s) to this note's Attachments; the placeholder was removed so they were not inserted.'`;
   - when every upload fails: `typeof err?.detail === 'string' ? err.detail : t('option:notesSearch.attachmentUploadFailed', …)`.

**Wiring:**
- `handleAttachmentInputChange` becomes `insertAttachments(Array.from(files), 'picker')`, then clears the input.
- New `handleMarkdownPaste`: `const files = getPastedImageFiles(e.clipboardData)`. If there are none, return without `preventDefault`. Otherwise `e.preventDefault()` and `void insertAttachments(files, 'paste')`.
- `handleWysiwygPaste`: run the same image check first. The existing text path is unchanged.

- [ ] **Step 1: Write the failing tests**

```tsx
// helper: paste into the textarea
const pasteFiles = (el: Element, files: File[], text = "") =>
  fireEvent.paste(el, { clipboardData: { files, getData: (t: string) => (t === "text/plain" ? text : ""), types: ["Files"] } })

it("pasting a screenshot into a saved note uploads it and inserts it at the cursor", async () => {
  // save the note as in stage4, value "Body", cursor at the end
  pasteFiles(textarea, [new File(["x"], "image.png", { type: "image/png" })])
  await waitFor(() => expect(textarea.value).toContain("![diagram.png](/api/v1/notes/22/attachments/diagram.png)"))
  expect(textarea.value).not.toMatch(/Uploading image…/)
  const form = uploadCalls()[0][0].body as FormData
  expect((form.get("file") as File).name).toMatch(/^screenshot-\d{8}-\d{6}\.png$/)
})

it("pastes text when clipboard has image and text", () => {
  pasteFiles(textarea, [png], "A1\tB1")
  expect(uploadCalls()).toHaveLength(0)
})

it("keeps text typed while the upload is in flight", async () => {
  // the upload mock resolves on a deferred promise
  pasteFiles(textarea, [png])
  await waitFor(() => expect(textarea.value).toMatch(/\[Uploading image… #[a-z0-9]{6}\]/))
  fireEvent.change(textarea, { target: { value: textarea.value + " typed later" } })
  resolveUpload()
  await waitFor(() => expect(textarea.value).toContain("![diagram.png]("))
  expect(textarea.value).toContain("typed later")
})

it("removes the placeholder and shows the server detail on failure", async () => {
  // the upload mock rejects with Object.assign(new Error("413"), { detail: "Attachment exceeds maximum size" })
  pasteFiles(textarea, [png])
  await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith("Attachment exceeds maximum size"))
  expect(textarea.value).not.toMatch(/Uploading image…/)
})

it("does not insert when the placeholder was deleted mid-upload", async () => {
  // deferred upload; after the placeholder appears, set the textarea value to "Body" (placeholder deleted), then resolve
  await waitFor(() => expect(mockMessageInfo).toHaveBeenCalledWith(expect.stringContaining("Attachments")))
  expect(textarea.value).toBe("Body")
})

it("auto-saves a new note before uploading a pasted screenshot", async () => {
  // type a title + body but don't click save
  pasteFiles(textarea, [png])
  await waitFor(() => expect(textarea.value).toContain("![diagram.png]("))
  const order = mockBgRequest.mock.calls.map(([r]) => `${String(r.method || "GET").toUpperCase()} ${r.path}`)
  expect(order.indexOf("POST /api/v1/notes/")).toBeLessThan(order.indexOf("POST /api/v1/notes/22/attachments"))
})

it("removes the placeholder and warns when the auto-save fails", async () => {
  // POST /api/v1/notes/ rejects
  pasteFiles(textarea, [png])
  await waitFor(() => expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining("Save this note")))
  expect(textarea.value).not.toMatch(/Uploading image…/)
})

it("uses execCommand insertText for the placeholder when available", async () => {
  const exec = vi.spyOn(document, "execCommand").mockReturnValue(false)
  pasteFiles(textarea, [png])
  expect(exec).toHaveBeenCalledWith("insertText", false, expect.stringMatching(/^\[Uploading image… #/))
})

it("WYSIWYG: pasting a screenshot uploads instead of letting the browser insert an <img>", async () => {
  // switch to WYSIWYG mode (see stage40 tests for the toggle test id); richEditor = the contentEditable
  const notPrevented = fireEvent.paste(richEditor, { clipboardData: { files: [png], getData: () => "", types: ["Files"] } })
  expect(notPrevented).toBe(false) // preventDefault was called
  await waitFor(() => expect(uploadCalls()).toHaveLength(1))
})
```

Each test's assertions are fixed above. Setup can borrow from `stage4` (save flow) and `stage40` (WYSIWYG toggle).

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `npx vitest run src/components/Notes/__tests__/NotesManagerPage.paste-images.test.tsx --no-file-parallelism`
Expected: FAIL (no paste handling).

- [ ] **Step 3: Implement** as specified above.

- [ ] **Step 4: Run the new tests plus the existing attachment and editing suites**

Run: `npx vitest run src/components/Notes/__tests__/NotesManagerPage.paste-images.test.tsx src/components/Notes/__tests__/NotesManagerPage.stage4.revision-attachments.test.tsx src/components/Notes/__tests__/NotesManagerPage.stage40.advanced-editing-navigation.test.tsx src/components/Notes/__tests__/NotesManagerPage.stage41.offline-drafting-sync.test.tsx --no-file-parallelism`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add apps/packages/ui/src/components/Notes/
git commit -m "feat(notes): paste screenshots into notes; uploads keep text typed meanwhile"
```

---

### Task 5: Whole-area regression run + manual check

- [ ] **Step 1: Run the Notes and Common suites**

Run: `npx vitest run src/components/Notes src/components/Common src/services/__tests__/note-attachment-images.test.ts --no-file-parallelism`
Expected: no new failures compared with the same command on the base commit. Compare against the merge base before calling any failure pre-existing.

- [ ] **Step 2: Type-check**

Run from `apps/packages/ui`: `npx tsc --noEmit -p .`
Expected: no new errors in touched files.

- [ ] **Step 3: Manual check in the running WebUI** (`/notes`)
  - Take a screenshot to the clipboard and paste it into a saved note. The placeholder appears, then the image, and the preview shows it.
  - Paste into a brand-new note. It's saved, then the image is inserted.
  - Copy cells from a spreadsheet and paste. Text is pasted.
  - Open an existing note that has an old `![x](/api/v1/notes/…)` attachment. It now displays.
  - Type in split view. The image doesn't flicker, and the Network tab shows no repeated GETs.
