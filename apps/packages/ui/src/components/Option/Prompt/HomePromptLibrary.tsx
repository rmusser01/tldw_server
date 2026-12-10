import React, { useId, useState } from "react"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { useTranslation } from "react-i18next"
import { Button, Input, Select } from "antd"
import { ArrowLeft, ArrowRight } from "lucide-react"
import {
  getServerPromptDetail,
  getServerPromptPage,
  type ServerPromptDetail
} from "@/services/server-prompt-library"
import { updateLibraryPromptServer, type LibraryPromptWritePayload } from "@/services/prompts-api"

const pageSize = 25

export function HomePromptLibrary({
  ownerId,
  online
}: {
  ownerId: string | null
  online: boolean
}) {
  const { t } = useTranslation("settings")
  if (!ownerId || !online)
    return (
      <p role="status" className="text-sm text-text-muted">
        {t("managePrompts.home.connect", {
          defaultValue: "Connect to your server and sign in to open your home library."
        })}
      </p>
    )
  return <OwnedLibrary key={ownerId} owner={ownerId} />
}

function OwnedLibrary({ owner }: { owner: string }) {
  const { t } = useTranslation("settings")
  const [page, setPage] = useState(1)
  const [selected, select] = useState<string | null>(null)
  const listing = useQuery({
    queryKey: ["homePromptLibrary", owner, page],
    queryFn: ({ signal }) =>
      getServerPromptPage(page, pageSize, { expectedOwnerId: owner, signal }),
    enabled: selected === null,
    retry: false
  })
  if (selected)
    return <OpenPrompt key={selected} owner={owner} uuid={selected} back={() => select(null)} />
  return (
    <section
      className="space-y-4"
      aria-label={t("managePrompts.segmented.home", { defaultValue: "Home library" })}
    >
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-lg font-semibold text-text">
          {t("managePrompts.segmented.home", { defaultValue: "Home library" })}
        </h2>
        <Button onClick={() => void listing.refetch()} loading={listing.isFetching}>
          {t("managePrompts.home.refresh", { defaultValue: "Refresh" })}
        </Button>
      </div>
      {listing.isPending ? (
        <p role="status">{t("managePrompts.home.loading", { defaultValue: "Loading prompts…" })}</p>
      ) : listing.isError ? (
        <div role="alert">
          <p>
            {t("managePrompts.home.listError", {
              defaultValue: "The home library could not be loaded."
            })}
          </p>
          <Button onClick={() => void listing.refetch()}>
            {t("managePrompts.home.retry", { defaultValue: "Try again" })}
          </Button>
        </div>
      ) : !listing.data.items.length ? (
        <p className="text-sm text-text-muted">
          {t("managePrompts.home.empty", {
            defaultValue: "No saved prompts or recipes on this page."
          })}
        </p>
      ) : (
        <ul className="divide-y divide-border">
          {listing.data.items.map((item) => (
            <li key={item.uuid || item.id}>
              <button
                type="button"
                className="flex w-full items-center gap-4 rounded px-2 py-3 text-left text-text hover:bg-surface2 focus-visible:outline-primary"
                disabled={!item.uuid}
                onClick={() => select(item.uuid)}
              >
                <span className="min-w-0 flex-1">
                  <span className="block break-words font-medium">{item.name}</span>
                  {item.author && (
                    <span className="block text-sm text-text-muted">{item.author}</span>
                  )}
                </span>
                <span className="text-sm text-text-muted">
                  {item.artifact_type === "recipe"
                    ? t("managePrompts.home.recipe", { defaultValue: "Recipe" })
                    : t("managePrompts.home.prompt", { defaultValue: "Prompt" })}
                </span>
                <ArrowRight aria-hidden="true" className="size-4" />
              </button>
            </li>
          ))}
        </ul>
      )}
      {(page > 1 || listing.data?.hasMore) && (
        <nav
          aria-label={t("managePrompts.home.pages", { defaultValue: "Home library pages" })}
          className="flex items-center gap-3"
        >
          <Button disabled={page === 1} onClick={() => setPage(page - 1)}>
            {t("managePrompts.home.previous", { defaultValue: "Previous" })}
          </Button>
          <span>{t("managePrompts.home.page", { defaultValue: "Page {{page}}", page })}</span>
          <Button disabled={!listing.data?.hasMore} onClick={() => setPage(page + 1)}>
            {t("managePrompts.home.next", { defaultValue: "Next" })}
          </Button>
        </nav>
      )}
    </section>
  )
}

function OpenPrompt({ owner, uuid, back }: { owner: string; uuid: string; back: () => void }) {
  const { t } = useTranslation("settings")
  const cache = useQueryClient()
  const [saved, setSaved] = useState(false)
  const detail = useQuery({
    queryKey: ["homePromptDetail", owner, uuid],
    queryFn: async () => {
      const row = await getServerPromptDetail(uuid, owner)
      if (row.uuid !== uuid) throw new Error("The prompt identity changed.")
      return row
    },
    refetchOnMount: "always",
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    retry: false
  })
  return (
    <section className="max-w-4xl space-y-4">
      <Button type="text" icon={<ArrowLeft aria-hidden="true" className="size-4" />} onClick={back}>
        {t("managePrompts.home.back", { defaultValue: "Back to home library" })}
      </Button>
      {saved && (
        <p role="status">
          {t("managePrompts.home.saved", { defaultValue: "Saved to the home library." })}
        </p>
      )}
      {detail.isFetching ? (
        <p role="status">{t("managePrompts.home.opening", { defaultValue: "Opening prompt…" })}</p>
      ) : detail.isError || !detail.data ? (
        <div role="alert">
          <p>
            {t("managePrompts.home.openError", {
              defaultValue: "This prompt could not be opened."
            })}
          </p>
          <Button onClick={() => void detail.refetch()}>
            {t("managePrompts.home.retry", { defaultValue: "Try again" })}
          </Button>
        </div>
      ) : (
        <PromptFields
          row={detail.data}
          owner={owner}
          reload={() => {
            setSaved(false)
            void detail.refetch()
          }}
          changed={() => setSaved(false)}
          onSaved={() => {
            setSaved(true)
            void cache.invalidateQueries({ queryKey: ["homePromptLibrary", owner] })
            void detail.refetch()
          }}
        />
      )}
    </section>
  )
}

type TextKey = "name" | "author" | "details" | "system_prompt" | "user_prompt"

function PromptFields({
  row,
  owner,
  onSaved,
  changed,
  reload
}: {
  row: ServerPromptDetail
  owner: string
  onSaved: () => void
  changed: () => void
  reload: () => void
}) {
  const { t } = useTranslation("settings")
  const prefix = useId()
  const [edits, setEdits] = useState<Partial<LibraryPromptWritePayload>>({})
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState("")
  const edit = (patch: Partial<LibraryPromptWritePayload>) => {
    changed()
    setEdits((previous) => ({ ...previous, ...patch }))
  }
  const fields: [TextKey, string][] = [
    ["name", t("managePrompts.home.name", { defaultValue: "Name" })],
    ["author", t("managePrompts.home.author", { defaultValue: "Author" })],
    ["details", t("managePrompts.home.details", { defaultValue: "Details" })],
    ["system_prompt", t("managePrompts.home.system", { defaultValue: "System prompt" })],
    ["user_prompt", t("managePrompts.home.user", { defaultValue: "User prompt" })]
  ]
  const plain =
    row.prompt_format === "legacy" &&
    row.artifact_type === "prompt" &&
    row.prompt_definition == null &&
    row.stored_definition_text == null &&
    !row.compatibility_only
  const canSave = row.version !== undefined && !!row.artifact_type
  const definition =
    row.stored_definition_text ??
    (row.prompt_definition ? JSON.stringify(row.prompt_definition, null, 2) : null)
  const save = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!canSave || saving || !row.version) return
    setSaving(true)
    setError("")
    try {
      const { keywords, ...textEdits } = edits
      const previousKeywords = row.keywords ?? []
      const membershipChanged =
        keywords !== undefined &&
        (keywords.length !== previousKeywords.length ||
          keywords.some((word) => !previousKeywords.includes(word)))
      await updateLibraryPromptServer(
        row.uuid,
        {
          ...Object.fromEntries(
            Object.entries(textEdits).filter(([key, value]) => value !== row[key as TextKey])
          ),
          expected_version: row.version,
          ...(membershipChanged ? { keywords, expected_keywords: previousKeywords } : {})
        },
        owner
      )
      onSaved()
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : t("managePrompts.home.saveError", { defaultValue: "The prompt could not be saved." })
      )
    } finally {
      setSaving(false)
    }
  }
  return (
    <form onSubmit={(event) => void save(event)} className="space-y-4">
      <h2 className="break-words text-lg font-semibold text-text">{row.name}</h2>
      {row.compatibility_only && (
        <p className="text-sm text-text-muted">
          {t("managePrompts.home.foreign", {
            defaultValue:
              "Edit the definition in its originating library. You can change the name, author, details and keywords here."
          })}
        </p>
      )}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {fields.map(([key, label]) => {
          const value = edits[key] ?? row[key]
          const lane = key === "system_prompt" || key === "user_prompt"
          const shared = {
            id: `${prefix}-${key}`,
            value: value ?? "",
            readOnly: !canSave || (lane && !plain),
            disabled: saving,
            placeholder:
              value == null ? t("managePrompts.home.unset", { defaultValue: "Unset" }) : undefined,
            onChange: (event: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) =>
              edit({ [key]: event.target.value })
          }
          return (
            <div key={key} className={key === "details" ? "sm:col-span-2" : undefined}>
              <label className="mb-1 block text-sm font-medium" htmlFor={shared.id}>
                {label}
              </label>
              {lane || key === "details" ? (
                <Input.TextArea {...shared} rows={lane ? 4 : 2} />
              ) : (
                <Input {...shared} required={key === "name"} />
              )}
            </div>
          )
        })}
      </div>
      <div>
        <label className="mb-1 block text-sm font-medium" htmlFor={`${prefix}-keywords`}>
          {t("managePrompts.home.keywords", { defaultValue: "Keywords" })}
        </label>
        <Select
          id={`${prefix}-keywords`}
          mode="tags"
          className="w-full"
          disabled={!canSave || saving}
          value={edits.keywords ?? row.keywords ?? []}
          onChange={(keywords) => edit({ keywords })}
        />
      </div>
      {definition !== null && (
        <details>
          <summary className="cursor-pointer font-medium">
            {t("managePrompts.home.definition", { defaultValue: "Stored definition" })}
          </summary>
          <pre className="mt-2 max-h-72 overflow-auto whitespace-pre-wrap break-words rounded bg-surface2 p-3 text-sm">
            {definition}
          </pre>
        </details>
      )}
      {error && (
        <div role="alert" className="space-y-2">
          <p>{error}</p>
          <Button onClick={reload}>
            {t("managePrompts.home.reload", { defaultValue: "Discard draft and reload" })}
          </Button>
        </div>
      )}
      {canSave && (
        <Button
          htmlType="submit"
          type="primary"
          loading={saving}
          disabled={!Object.keys(edits).length || !(edits.name ?? row.name).trim()}
        >
          {t("managePrompts.home.save", { defaultValue: "Save changes" })}
        </Button>
      )}
    </form>
  )
}
