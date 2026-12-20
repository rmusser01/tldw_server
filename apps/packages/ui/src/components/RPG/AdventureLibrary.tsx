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
  const [selection, setSelection] = useState<{
    revision: string
    choices: Record<number, string>
  }>()
  const draft = useRpgRead(
    ["adventure-preview", session.id, media],
    (signal) => rpg.previewAdventure(session.id, media, signal),
    !!media
  )
  const write = useRpgWrite({ preserveRetryOnRefresh: true })
  const revision = draft.data?.revision ?? ""
  const choices = selection?.revision === revision ? selection.choices : {}
  const setChoices = (next: Record<number, string>) =>
    setSelection({ revision, choices: next })
  const rows = draft.data?.sections ?? []
  const selected = rows.filter(
    (row) => choices[row.index] && choices[row.index] !== "skip"
  )
  const valid =
    selected.length > 0 &&
    selected.length <= 100 &&
    rows.every((row) => !!choices[row.index])
  function close() {
    select(0)
    setChoices({})
  }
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
      {library.map(({ id, item }) => (
        <details key={id}>
          <summary>
            {label(item.kind)} · Media {label(item.media_id)} · line{" "}
            {label(item.line)} · {label(item.visibility)}
          </summary>
          <p>{label(item.text)}</p>
        </details>
      ))}
    </section>
  )
}
