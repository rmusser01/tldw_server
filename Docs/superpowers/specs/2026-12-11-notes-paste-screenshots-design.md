# Notes: paste screenshots + show attached images

Date: 2026-12-11
Size: small change

## Intent

On the WebUI `/notes` page, a user wants to paste screenshots straight into a
note and see them inline. Today the Attach button uploads images and inserts
`![name](/api/v1/notes/{id}/attachments/{file})`, but the image never displays.

## Root cause of the display bug

`Common/Markdown.tsx`'s `img` renderer emits a plain `<img src="/api/v1/...">`.
The browser sends no `X-API-KEY` / `Authorization: Bearer` header, so the
server rejects the request. The upload itself is fine.

## Goals

1. Note-attachment images render wherever the shared `Markdown` component
   renders them: notes preview/split, Notes Studio, graph preview, chat. This
   holds in every auth mode and in the browser extension, and existing notes
   are fixed with no migration.
2. Pasting one or more clipboard images into the note editor (markdown or
   WYSIWYG mode) uploads them and inserts image markdown at the cursor.
3. Pasting into a never-saved note saves it first, then uploads.

## Non-goals

- Rendering images inside the WYSIWYG (rich-text) surface. There,
  `![name](url)` already round-trips as `!` + a link, and stays that way.
- Drag-and-drop, resizing, captions, image editing.
- Backend changes.
- Images in exported notes (they keep relative server URLs).

## Approaches

- **A. Authenticated fetch → blob URL (chosen).** The Markdown `img` renderer
  recognises note-attachment paths and renders a component that fetches the
  bytes via `bgRequest` (`responseType: "arrayBuffer"`) and shows them through
  a blob object URL. Same pattern as `ManagedMarkdownImage` /
  `services/flashcard-assets.ts`.
- B. Signed/tokenised URLs so a plain `<img>` works. Rejected: backend and
  security surface, and URLs stored in note bodies would expire.
- C. Embed screenshots as `data:` URIs in the note body. Rejected: bloats note
  content, search index, sync and revision history.

## Design

### Display

- In `Markdown.tsx`'s `img`, a src that matches the note-attachment path
  renders a new authenticated-image component. Other srcs keep their current
  behaviour.
- **Strict path match (security).** Markdown reaches this renderer from
  imports, chatbooks, sync and LLM output, so an attacker-shaped src must never
  turn into an authenticated request to some other endpoint. Accept only:
  - a relative path `^/api/v1/notes/<seg>/attachments/<seg>$`, optionally
    followed by `?dataset_id=<value>`;
  - each `<seg>` is non-empty, contains no `/`, `?` or `#`, and after decoding
    is not `.` or `..` and contains no `/` or `\`.

  Anything else, including absolute URLs and `%2F`/`%2e%2e` tricks, falls
  through to the existing behaviour. The request is always a GET.
- **Shared object-URL cache with deferred revoke.** Key the cache by src,
  ref-counted like `flashcard-assets.ts`, but revoke only after a short grace
  period (~30s) once the count reaches 0. Reason: the preview re-renders on
  every keystroke, and react-markdown remounts images whenever siblings shift.
  The flashcard cache revokes immediately, so it would refetch on each remount,
  causing flicker and burning the `notes.attachments.get` rate limit.
- Loading/error placeholders match `ManagedMarkdownImage`. The error state
  shows the alt text.

### Paste

- Factor the per-file upload out of `handleAttachmentInputChange` in
  `NotesManagerPage.tsx` into one function taking `File[]`. The file input and
  the paste handlers both call it.
- **Which pastes are image pastes.** Treat a paste as an image paste only when
  `clipboardData` has image files **and no non-empty `text/plain`**. Copying
  cells or text from Excel, Google Sheets, Word or Slides also puts a PNG
  rendering on the clipboard; preferring the image would turn every table paste
  into a picture. Screenshot tools and browser "Copy image" put no text/plain
  there, so they still upload.
- Markdown textarea: a new `onPaste` handler. WYSIWYG: `handleWysiwygPaste`
  checks for an image paste first. Today a screenshot pasted there falls through
  to the browser, which inserts an inline `<img>`; the HTML→markdown conversion
  then silently drops it. This change fixes that.
- **Placeholder, not stale content (data-loss fix).** The current Attach
  handler builds the new content from `ed.content` captured *before* the
  awaited upload, so anything typed during the upload is overwritten. Instead:
  1. On paste, insert a unique placeholder at the cursor immediately:
     `[Uploading image… #<6-char id>]`. It must be plain text, not link
     syntax: `markdownToWysiwygHtml` turns `[x](scheme:…)` into an `<a>` and
     drops unsafe schemes, so a link-shaped placeholder would not survive a
     WYSIWYG re-render. In the textarea, use
     `document.execCommand('insertText')` so native undo and cursor placement
     keep working; fall back to a programmatic insert when it returns false
     (jsdom, older browsers). This also gives instant feedback.
  2. When the upload finishes, read the *latest* content (expose the hook's
     existing `contentRef`) and replace that placeholder with the real
     markdown. On failure, remove the placeholder and show the error.
  3. If the placeholder is gone (deleted, or the user switched notes), don't
     insert anything. Tell the user the file is in the note's Attachments.
  4. The Attach button uses the same path, which fixes its stale-content bug.
- **Meaningful file names.** Clipboard screenshots all arrive as `image.png`.
  Rename them client-side to `screenshot-YYYYMMDD-HHMMSS[-n].png`. Use hyphens,
  not underscores: WYSIWYG mode reads `_x_` as italics. Files picked through
  Attach keep their names.
- Surface the server's error detail when there is one, e.g. "too large" (the
  limit is 25 MB) or "unsupported type". Otherwise use the generic message.

### Unsaved note

- If `selectedId` is null: insert the placeholder, then
  `await saveNote({ showSuccessMessage: false })`. The note is created with the
  placeholder in it, which survives the post-create `loadDetail` reload. Then
  read the new id from the hook's `selectedIdRef` (expose it; today it isn't
  returned) and upload.
- If the save returns false (for example, an autosave is already in flight),
  remove the placeholder and show the existing "save first" warning.

## Known limits (accepted)

- Switching notes mid-upload can leave the placeholder text in the note you
  left, if it was autosaved first. The upload still lands in that note's
  Attachments. Uploads are usually sub-second.
- Undo after the placeholder is swapped for the real markdown follows the app's
  existing programmatic-edit behaviour, the same as the toolbar buttons.

## Tests

- Path matcher: accepts real attachment URLs with and without `dataset_id`;
  rejects absolute URLs, other `/api/v1` paths, `..`, `%2F` and `%2e%2e`.
- Authenticated image: fetches via `bgRequest` and renders a blob URL; shows
  the alt-text error state on failure; a remount within the grace period does
  not refetch.
- Paste classification: image only → upload; image + text → normal text paste;
  text only → normal paste.
- Placeholder: replaced when present, removed on failure, no insert when
  missing; text typed during the upload survives.
- Unsaved note: save → upload → insert; failed save → warning, placeholder
  removed.

## Left to the builder

- Exact component/file names and test placement under the existing Notes and
  Common `__tests__` folders.
