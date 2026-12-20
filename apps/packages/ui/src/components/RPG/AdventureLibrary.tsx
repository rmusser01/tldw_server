import React, { useState } from "react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { entities, label, type World } from "./solo-state"
import {
  field,
  heading,
  panel,
  useRpgRead,
  useRpgWrite
} from "./workspace-data"

type Props = { session: RpgSession; state: World; readOnly: boolean }

export function AdventureLibrary({ session, state, readOnly }: Props) {
  const [source, setSource] = useState("")
  const [media, select] = useState(0)
  const [reviewCursor, setReviewCursor] = useState<number>()
  const stale = !!media && reviewCursor !== session.last_event_sequence
  const [selection, setSelection] = useState<{
    revision: string
    choices: Record<number, string>
  }>()
  const draft = useRpgRead(
    ["adventure-preview", session.id, media],
    (signal) => rpg.previewAdventure(session.id, media, signal),
    !!media
  )
  const write = useRpgWrite({
    preserveRetryOnRefresh: true,
    refreshOnSuccess: "adventure"
  })
  const revision = draft.data?.revision ?? ""
  const choices = selection?.revision === revision ? selection.choices : {}
  const setChoices = (next: Record<number, string>) =>
    setSelection({ revision, choices: next })
  const rows = draft.data?.sections ?? []
  const selected = rows.filter(
    (row) => choices[row.index] && choices[row.index] !== "skip"
  )
  // Mirror the compact, UTF-8 adventure.published event payload. Key order
  // differs from the canonical server JSON but does not affect byte length.
  const sections = Object.fromEntries(
    selected.map((row) => [
      `${media}-${row.index}`,
      { ...row, media_id: media, revision, visibility: choices[row.index] }
    ])
  )
  const bytes = new TextEncoder().encode(
    JSON.stringify({ source_id: String(media), sections })
  ).length
  const limit =
    selected.length > 100
      ? "Select up to 100 sections. Omit some passages to continue."
      : bytes > 64 * 1024
        ? "The selected passages exceed 64 KiB. Omit some passages to continue."
        : ""
  const valid =
    !stale &&
    !limit &&
    selected.length > 0 &&
    rows.every((row) => !!choices[row.index])
  function close() {
    select(0)
    setChoices({})
  }
  const [search, filter] = useState("")
  const library = entities(state.adventure)
  return (
    <section
      className={panel + " text-sm break-words"}
      aria-label="Adventure library"
    >
      <h3 className={heading}>Adventure library</h3>
      <p>
        Import a text document from Media. Use headings for scenes, maps, NPCs,
        encounters, treasure and objectives.
      </p>
      {!readOnly && (
        <fieldset className="space-y-2" disabled={write.busy}>
          <label>
            Media ID
            <input
              className={field}
              type="number"
              min={1}
              value={source}
              onChange={(e) => {
                close()
                setSource(e.target.value)
              }}
            />
          </label>
          <Button
            disabled={
              !Number.isSafeInteger(Number(source)) || Number(source) < 1
            }
            onClick={() => {
              setReviewCursor(session.last_event_sequence)
              setChoices({})
              if (media) void draft.refetch()
              else select(Number(source))
            }}
          >
            Preview adventure
          </Button>
          {!!media &&
            (draft.isFetching ? (
              <p>Reading source…</p>
            ) : draft.isError ? (
              <p role="alert">
                Cannot preview this item. Check access, text content and
                document size.
              </p>
            ) : (
              draft.data && (
                <>
                  <p>
                    Publishing replaces prior sections from this item. Choose a
                    visibility for each. Hidden sections can be revealed later.
                  </p>
                  <fieldset disabled={stale} className="space-y-2">
                    {rows.map((row) => (
                      <article
                        key={row.index}
                        className="rounded-lg bg-surface2 p-3"
                      >
                        <strong>
                          {row.kind} · Media {media} · line {row.line}
                        </strong>
                        <p className="whitespace-pre-line">{row.text}</p>
                        <label>
                          Visibility for section {row.index + 1}
                          <select
                            className={field}
                            value={choices[row.index] ?? ""}
                            onChange={(e) =>
                              setChoices({
                                ...choices,
                                [row.index]: e.target.value
                              })
                            }
                          >
                            <option value="">Choose visibility</option>
                            <option value="skip">Omit</option>
                            <option value="private">GM only</option>
                            <option value="hidden">
                              Hidden until discovered
                            </option>
                            <option value="players">Players only</option>
                            <option value="table">
                              Entire table and linked GM
                            </option>
                          </select>
                        </label>
                      </article>
                    ))}
                  </fieldset>
                  {stale ? (
                    <p role="alert">
                      The session changed. Preview again and review the latest
                      visibility before publishing.
                    </p>
                  ) : (
                    limit && <p role="alert">{limit}</p>
                  )}
                  <Button
                    disabled={!valid}
                    onClick={() =>
                      write.save(
                        (key) =>
                          rpg.publishAdventure(
                            key,
                            session,
                            media,
                            draft.data!.revision,
                            selected.map(({ index }) => ({
                              index,
                              visibility: choices[index]
                            }))
                          ),
                        close
                      )
                    }
                  >
                    Publish reviewed sections
                  </Button>
                  <Button variant="ghost" onClick={close}>
                    Cancel
                  </Button>
                </>
              )
            ))}
        </fieldset>
      )}
      {write.issue}
      {!!library.length && (
        <label>
          Search reviewed passages
          <input
            className={field}
            value={search}
            onChange={(e) => filter(e.target.value)}
          />
        </label>
      )}
      {library
        .filter(({ item }) => matches(item, search))
        .map(({ id, item }) => (
          <details key={id}>
            <summary>
              {label(item.kind)} · Media {label(item.media_id)} · line{" "}
              {label(item.line)} · {label(item.visibility)}
            </summary>
            <p>{label(item.text)}</p>
            {!readOnly && (
              <label>
                Visible to
                <select
                  className={field}
                  value={label(item.visibility)}
                  disabled={write.busy}
                  onChange={(e) => {
                    const visibility = e.target.value
                    write.save((key) =>
                      rpg.record(key, session, {
                        event_type: "adventure.visibility",
                        event_payload: { section_id: id, visibility }
                      })
                    )
                  }}
                >
                  <option value="private">GM only</option>
                  <option value="hidden">Hidden until discovered</option>
                  <option value="players">Players</option>
                  <option value="table">Whole table and AI GM</option>
                </select>
              </label>
            )}
          </details>
        ))}
    </section>
  )
}

function matches(item: World, search: string) {
  return (label(item.kind) + " " + label(item.text))
    .toLowerCase()
    .includes(search.trim().toLowerCase())
}

export function SharedExcerpts({
  sections
}: {
  sections: { kind: string; line: number; text: string }[]
}) {
  const [search, filter] = useState("")
  const results = sections.filter((item) => matches(item, search))
  return (
    <section className={panel + " text-sm break-words"}>
      <h3 className={heading}>Known passages</h3>
      <label>
        Search known passages
        <input
          className={field}
          value={search}
          onChange={(e) => filter(e.target.value)}
        />
      </label>
      {!results.length && <p>No matching passages.</p>}
      {results.map((row, i) => (
        <article key={i}>
          <small>
            {row.kind} · line {row.line}
          </small>
          <p>{row.text}</p>
        </article>
      ))}
    </section>
  )
}
