import React from "react"
import { useTranslation } from "react-i18next"
import { Button, Modal, Select } from "antd"
import {
  appendToNote,
  searchNotesByTitle,
  type AppendToNoteErrorCode,
  type NoteSearchOptionRow
} from "@/services/notes-workspace"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"

interface AddToNoteModalProps {
  open: boolean
  markdown: string
  onClose: () => void
  onAdded: (note: { id: string; title: string }) => void
}

/** Picks an existing note and appends the excerpt Markdown to it. Mount it only while open, so each opening starts fresh. */
export const AddToNoteModal: React.FC<AddToNoteModalProps> = ({ open, markdown, onClose, onAdded }) => {
  const { t } = useTranslation(["option", "common"])
  const [query, setQuery] = React.useState("")
  const [notes, setNotes] = React.useState<NoteSearchOptionRow[]>([])
  const [selected, setSelected] = React.useState<NoteSearchOptionRow | null>(null)
  const [adding, setAdding] = React.useState(false)
  const [error, setError] = React.useState<string | null>(null)
  const [searchError, setSearchError] = React.useState<string | null>(null)

  React.useEffect(() => {
    if (!open) return
    let cancelled = false
    const timer = window.setTimeout(() => {
      searchNotesByTitle(query, 20).then(
        (rows) => {
          if (cancelled) return
          setNotes(rows)
          setSearchError(null)
        },
        (e: unknown) => {
          if (cancelled) return
          setNotes([])
          setSearchError(formatServerRequestErrorToast(
            e,
            t("option:documentWorkspace.addToNoteSearchFailed", { defaultValue: "Could not search notes." }),
            t
          ))
        }
      )
    }, query ? 250 : 0)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [open, query, t])

  const options = React.useMemo(() => {
    const rows = selected && !notes.some((n) => n.id === selected.id) ? [selected, ...notes] : notes
    return rows.map((n) => ({ value: n.id, label: n.title || n.id }))
  }, [notes, selected])

  const add = async () => {
    if (!selected || adding) return
    setAdding(true)
    setError(null)
    try {
      onAdded(await appendToNote(selected.id, markdown))
    } catch (e) {
      const code = (e as { code?: AppendToNoteErrorCode } | null)?.code
      setError(
        code === "note_without_version"
          ? t("option:documentWorkspace.addToNoteNoVersion", {
              defaultValue: "This note has no version, so it was not changed."
            })
          : formatServerRequestErrorToast(
              e,
              t("option:documentWorkspace.addToNoteFailed", { defaultValue: "Could not add the excerpt to that note." }),
              t
            )
      )
    } finally {
      setAdding(false)
    }
  }

  const placeholder = t("option:documentWorkspace.addToNoteSearch", { defaultValue: "Search notes by title" })
  return (
    <Modal
      title={t("option:documentWorkspace.addToNoteTitle", { defaultValue: "Add excerpt to a note" })}
      open={open}
      onCancel={onClose}
      footer={[
        <Button key="cancel" onClick={onClose}>
          {t("common:cancel", "Cancel")}
        </Button>,
        <Button key="add" type="primary" disabled={!selected} loading={adding} onClick={() => { void add() }}>
          {t("option:documentWorkspace.addToNoteConfirm", { defaultValue: "Add" })}
        </Button>
      ]}
    >
      <Select
        className="w-full"
        showSearch
        filterOption={false}
        placeholder={placeholder}
        aria-label={placeholder}
        value={selected?.id}
        options={options}
        onSearch={setQuery}
        onChange={(value) => {
          setSelected(notes.find((n) => n.id === String(value)) ?? selected)
          setError(null)
        }}
      />
      {(error || searchError) && (
        <p role="alert" className="mt-2 text-sm text-danger">
          {error || searchError}
        </p>
      )}
    </Modal>
  )
}

export default AddToNoteModal
