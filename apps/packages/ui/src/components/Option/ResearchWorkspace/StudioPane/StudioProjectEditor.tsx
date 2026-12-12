import React, { useEffect, useRef, useState } from "react"
import { Button, Input, Modal } from "antd"
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, History, Plus, Trash2 } from "lucide-react"
import { useTranslation } from "react-i18next"
import {
  changeStudioSlideMedia,
  newStudioProject,
  newStudioSlide,
  prepareStudioMedia,
  studioMediaUrl,
  type StudioProject
} from "@/services/workspace-artifact-deck"
import {
  loadWorkspaceArtifactProject,
  saveWorkspaceArtifactProject,
  studioProjectVersion,
  studioProjectVersions,
  STUDIO_PROJECT_TITLE_LIMIT
} from "@/services/workspace-artifact-project"
import type { GeneratedArtifact } from "@/types/workspace"
import { StoredSlides } from "./StoredAudioArtifactViewer"
import { getResponsiveArtifactModalProps } from "./hooks/useArtifactExport"

interface ProjectEditorProps {
  workspaceId: string
  artifact: GeneratedArtifact | null
  isCurrent: () => boolean
  isMobile: boolean
  onClose: () => void
  onSaved: () => void
}

type MediaKind = "image" | "audio"

/** A workspace revision stays in memory until its owner explicitly saves it. */
export default function StudioProjectEditor({
  workspaceId, artifact, isCurrent, isMobile, onClose, onSaved
}: ProjectEditorProps) {
  const { t } = useTranslation(["playground", "common"])
  const [loaded, setLoaded] = useState<StudioProject | null>(null)
  const [draft, setDraft] = useState<StudioProject | null>(() => artifact ? null : newStudioProject())
  const project = draft ?? loaded
  const [version, setVersion] = useState<number | null>(null)
  const versions = React.useMemo(() => loaded ? studioProjectVersions(loaded).reverse() : [], [loaded])
  const currentVersion = versions[0]?.number
  const preview = React.useMemo(
    () => loaded && version !== null ? studioProjectVersion(loaded, version) : null,
    [loaded, version]
  )
  const [index, setIndex] = useState(0)
  const [dirty, setDirty] = useState(false)
  const [discarding, setDiscarding] = useState(false)
  const [busy, setBusy] = useState<"media" | "save" | null>(null)
  const [error, setError] = useState<"load" | "save" | "restore" | MediaKind | null>(null)
  const [attempt, retry] = React.useReducer(value => value + 1, 0)
  const request = useRef<AbortController | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    request.current = controller
    if (artifact && isCurrent()) {
      setError(null)
      void loadWorkspaceArtifactProject(workspaceId, artifact, controller.signal).then(
        saved => {
          if (!controller.signal.aborted && isCurrent()) setLoaded(saved)
        },
        () => {
          if (!controller.signal.aborted && isCurrent())
            setError("load")
        }
      )
    }
    return () => controller.abort()
  }, [artifact, attempt, isCurrent, workspaceId])

  const selectVersion = (next: number | null) => {
    if (busy || (next !== null && !versions.some(item => item.number === next))) return
    setError(null)
    setVersion(next)
  }
  const cancel = () => {
    if (busy) return
    if (preview) return selectVersion(null)
    if (dirty) setDiscarding(!discarding)
    else onClose()
  }
  const update = (next: StudioProject) => {
    setDraft(next)
    setDirty(true)
    setError(null)
  }
  const canRestore = preview !== null && !dirty && version !== currentVersion
  const save = async () => {
    const signal = request.current?.signal
    if (!project || !signal || signal.aborted || busy || !isCurrent()) return
    if (preview && !canRestore) return
    setBusy("save")
    setError(null)
    try {
      await saveWorkspaceArtifactProject(workspaceId, artifact, preview ?? project, signal)
      if (signal.aborted || !isCurrent()) return
      onSaved()
      onClose()
    } catch {
      if (signal.aborted || !isCurrent()) return
      setError(preview ? "restore" : "save")
      setBusy(null)
    }
  }
  const attach = async (kind: MediaKind, file: File, imageIndex?: number) => {
    if (!project || busy || !isCurrent()) return
    setBusy("media")
    setError(null)
    try {
      const media = await prepareStudioMedia(file, kind)
      if (isCurrent()) update(changeStudioSlideMedia(project, index, kind, media, imageIndex))
    } catch {
      if (isCurrent()) setError(kind)
    } finally {
      if (isCurrent()) setBusy(null)
    }
  }

  const disabled = Boolean(busy) || discarding
  const titleError = project && (!project.title.trim() || project.title.includes("\0"))
    ? t("playground:studio.projectTitleRequired", "Enter a project title.")
    : project && !artifact && Array.from(project.title).length > STUDIO_PROJECT_TITLE_LIMIT
      ? t("playground:studio.projectTitleLimit", "Use up to {{limit}} characters for a new project title.", {
          limit: STUDIO_PROJECT_TITLE_LIMIT.toLocaleString()
        })
      : null
  const historyLabel = t("playground:studio.presentationHistory", "Version history")
  const editorLabel = artifact
    ? t("playground:studio.editPresentation", "Edit presentation")
    : t("playground:studio.newPresentation", "New presentation")
  const restoreLabel = version !== null
    ? t("playground:studio.restoreVersion", "Restore version {{version}}", { version })
    : undefined
  const footer = preview ? (
    <div className="flex flex-wrap items-center justify-end gap-2">
      <Button disabled={disabled} onClick={cancel}>
        {t("playground:studio.backToEditor", "Back to editor")}
      </Button>
      <Button
        type="primary"
        aria-label={restoreLabel}
        aria-busy={busy === "save"}
        loading={busy === "save"}
        disabled={disabled || !canRestore}
        onClick={save}
      >
        {restoreLabel}
      </Button>
    </div>
  ) : discarding ? (
    <div className="flex flex-wrap items-center justify-end gap-2">
      <span role="alert" className="me-auto">{t("playground:studio.discardPrompt", "Discard unsaved changes?")}</span>
      <Button autoFocus onClick={() => setDiscarding(false)}>{t("playground:studio.keepEditing", "Keep editing")}</Button>
      <Button danger onClick={onClose}>{t("playground:studio.discardChanges", "Discard changes")}</Button>
    </div>
  ) : (
    <div className="flex flex-wrap items-center justify-end gap-2">
      {currentVersion && (
        <Button
          className="me-auto"
          icon={<History size={16} />}
          disabled={disabled}
          onClick={() => selectVersion(currentVersion)}
        >
          {historyLabel}
        </Button>
      )}
      {dirty && <span className="me-auto text-sm text-text-muted">{t("playground:studio.unsavedChanges", "Unsaved changes")}</span>}
      <Button disabled={disabled} onClick={cancel}>{t("common:cancel", "Cancel")}</Button>
      {project && (
        <Button type="primary" loading={busy === "save"}
          disabled={disabled || (!!artifact && !dirty) || !!titleError} onClick={save}>
          {t("playground:studio.savePresentation", "Save presentation")}
        </Button>
      )}
    </div>
  )
  return (
    <Modal
      {...getResponsiveArtifactModalProps(isMobile, 820)}
      open
      centered={!isMobile}
      title={preview ? historyLabel : editorLabel}
      closable={!busy}
      onCancel={cancel}
      footer={footer}
    >
      {!project && !error && <p role="status">{t("playground:studio.openingProject", "Opening presentation…")}</p>}
      {preview ? (
        <div className="max-h-[66dvh] min-w-0 space-y-3 overflow-y-auto break-words p-1">
          <label className="block space-y-1 text-sm text-text">
            <span>{t("playground:studio.savedVersion", "Saved version")}</span>
            <select
              autoFocus
              className="w-full rounded border border-border bg-surface p-2 text-text"
              disabled={disabled}
              value={version ?? ""}
              onChange={event => selectVersion(Number(event.currentTarget.value))}
            >
              {versions.map(item => (
                <option key={item.number} value={item.number}>
                  {item.number === currentVersion
                    ? t("playground:studio.currentVersion", "Version {{number}} (current)", { number: item.number })
                    : t("playground:studio.previousVersion", "Version {{number}}", { number: item.number })}
                  {" · "}{item.title}{item.firstSlide && " · " + item.firstSlide}
                </option>
              ))}
            </select>
          </label>
          <p className="text-sm text-text-muted">
            {dirty
              ? t("playground:studio.unsavedBeforeRestore", "Save or discard your edits before restoring a version.")
              : t("playground:studio.restoreScope",
                  "Restoring saves the selected slides as a new version. All later versions stay available.")}
          </p>
          <StoredSlides key={version} deck={preview} />
        </div>
      ) : project && (
        <ProjectFields project={project} index={index} select={setIndex} update={update}
          attach={attach} disabled={disabled} titleError={titleError} />
      )}
      {busy === "media" && <p role="status">{t("playground:studio.checkingMedia", "Checking file…")}</p>}
      {error && !discarding && (
        <div role="alert" className="mt-2 space-y-2 text-error">
          {error === "load" && <p>{t("playground:studio.loadProjectError", "Couldn’t open this presentation. Retry or reopen it from Saved outputs.")}</p>}
          {error === "save" && <p>{t("playground:studio.saveProjectError",
            "Couldn’t save this presentation. Your edits are still here. Retry, or reopen the project to check for a newer revision.")}</p>}
          {error === "restore" && <p>{t("playground:studio.restoreProjectError",
            "Couldn’t restore this version. Reopen the presentation to check for a newer revision.")}</p>}
          {error === "image" && <p>{t("playground:studio.imageError", "Choose a PNG, JPEG, GIF or WebP image up to 5 MiB.")}</p>}
          {error === "audio" && <p>{t("playground:studio.narrationError", "Choose valid audio up to 50 MiB, such as an MP3 or WAV file.")}</p>}
          {!project && <Button onClick={retry}>{t("common:retry", "Retry")}</Button>}
        </div>
      )}
    </Modal>
  )
}

function ProjectFields({ project, index, select, update, attach, disabled, titleError }: {
  project: StudioProject
  index: number
  select: (index: number) => void
  update: (project: StudioProject) => void
  attach: (kind: MediaKind, file: File, imageIndex?: number) => void
  disabled: boolean
  titleError: string | null
}) {
  const { t } = useTranslation(["playground", "common"])
  const slide = project.slides[index]
  const images = slide.metadata?.images ?? []
  const narration = studioMediaUrl(project, index, "audio")
  const titleErrorId = React.useId()
  const player = useRef<HTMLAudioElement>(null)
  React.useLayoutEffect(() => {
    const audio = player.current
    return () => audio?.pause()
  }, [index, slide.metadata?.studio?.audio?.asset_ref])
  const last = project.slides.length - 1
  const edit = (field: "title" | "content" | "speaker_notes", value: string) => {
    const slides = [...project.slides]
    slides[index] = { ...slide, [field]: value }
    update({ ...project, slides })
  }
  const move = (to: number) => {
    const slides = [...project.slides]
    slides.splice(index, 1)
    slides.splice(to, 0, slide)
    update({ ...project, slides })
    select(to)
  }
  const add = () => {
    const slides = [...project.slides]
    slides.splice(index + 1, 0, newStudioSlide())
    update({ ...project, slides })
    select(index + 1)
  }
  const remove = () => {
    const slides = project.slides.filter((_, position) => position !== index)
    update({ ...project, slides })
    select(Math.min(index, slides.length - 1))
  }
  const picker = (kind: MediaKind, label: string, imageIndex?: number) => (
    <label className="relative inline-flex min-h-8 cursor-pointer items-center rounded border border-border bg-surface px-3 text-sm text-text hover:bg-surface2 focus-within:ring-2 focus-within:ring-primary">
      {label}
      <input
        className="sr-only"
        type="file"
        accept={kind === "image" ? ".png,.jpg,.jpeg,.gif,.webp" : ".mp3,.wav,.m4a,.opus,.ogg,.aac,.flac"}
        onChange={event => {
          const file = event.currentTarget.files?.[0]
          event.currentTarget.value = ""
          if (file) attach(kind, file, imageIndex)
        }}
      />
    </label>
  )
  return (
    <fieldset disabled={disabled} className="max-h-[66dvh] min-w-0 space-y-3 overflow-y-auto p-1 text-sm text-text">
      <label className="block space-y-1">
        <span>{t("playground:studio.projectTitle", "Project title")}</span>
        <Input value={project.title} required aria-invalid={!!titleError}
          aria-describedby={titleError ? titleErrorId : undefined}
          onChange={e => update({ ...project, title: e.target.value })} />
      </label>
      {titleError && <p role="alert" id={titleErrorId} className="text-error">{titleError}</p>}
      <p className="text-xs text-text-muted">
        {t("playground:studio.projectScope", "Edits stay in this workspace. The original in Slides stays unchanged.")}
        {" "}{t("playground:studio.historyRetention", "Earlier versions keep removed slides and media.")}
      </p>
      <div className="flex flex-wrap items-center gap-2 border-y border-border py-2">
        <Button aria-label={t("playground:studio.previousSlide", "Previous slide")} icon={<ChevronLeft size={16} />}
          disabled={!index} onClick={() => select(index - 1)} />
        <span aria-live="polite" className="tabular-nums">
          {t("playground:studio.slidePosition", "Slide {{position}} of {{total}}", { position: index + 1, total: last + 1 })}
        </span>
        <Button aria-label={t("playground:studio.nextSlide", "Next slide")} icon={<ChevronRight size={16} />}
          disabled={index === last} onClick={() => select(index + 1)} />
        <div className="ms-auto flex flex-wrap gap-2">
          <Button icon={<Plus size={16} />} onClick={add}>{t("playground:studio.addSlide", "Add slide")}</Button>
          <Button aria-label={t("playground:studio.moveSlideUp", "Move slide up")} icon={<ArrowUp size={16} />}
            disabled={!index} onClick={() => move(index - 1)} />
          <Button aria-label={t("playground:studio.moveSlideDown", "Move slide down")} icon={<ArrowDown size={16} />}
            disabled={index === last} onClick={() => move(index + 1)} />
          <Button aria-label={t("playground:studio.deleteSlide", "Delete slide")} icon={<Trash2 size={16} />}
            danger disabled={!last} onClick={remove} />
        </div>
      </div>
      <label className="block space-y-1">
        <span>{t("playground:studio.slideTitle", "Slide title")}</span>
        <Input value={slide.title ?? ""} onChange={e => edit("title", e.target.value)} />
      </label>
      <label className="block space-y-1">
        <span>{t("playground:studio.slideContent", "Slide content")}</span>
        <Input.TextArea rows={5} value={slide.content} onChange={e => edit("content", e.target.value)} />
      </label>
      <label className="block space-y-1">
        <span>{t("playground:studio.speakerNotes", "Speaker notes")}</span>
        <Input.TextArea rows={2} value={slide.speaker_notes ?? ""} onChange={e => edit("speaker_notes", e.target.value)} />
      </label>
      <div className="flex flex-wrap items-center gap-2">
        {images.length < 10 && picker("image", t("playground:studio.addImage", "Add image"))}
        {picker("audio", narration
          ? t("playground:studio.replaceNarration", "Replace narration")
          : t("playground:studio.addNarration", "Add narration"))}
      </div>
      {narration && (
        <div className="flex flex-wrap items-center gap-2">
          <audio key={index} ref={player} controls preload="metadata" className="min-w-0 max-w-full flex-auto"
            aria-label={t("playground:studio.slideNarration", "Slide {{position}} narration", { position: index + 1 })}
            src={narration} />
          <Button onClick={() => update(changeStudioSlideMedia(project, index, "audio", null))}>
            {t("playground:studio.unlinkNarration", "Unlink narration")}
          </Button>
        </div>
      )}
      {images.map((image, position) => (
        <div key={position} className="flex flex-wrap items-center gap-2 border-t border-border pt-2">
          <img className="me-auto max-h-28 max-w-full object-contain"
            alt={image.alt ?? t("playground:studio.slideImage", "Slide {{slide}} image {{image}}", { slide: index + 1, image: position + 1 })}
            src={studioMediaUrl(project, index, "image", position) ?? undefined} />
          {picker("image", t("playground:studio.replaceImage", "Replace image {{position}}", { position: position + 1 }), position)}
          <Button onClick={() => update(changeStudioSlideMedia(project, index, "image", null, position))}>
            {t("playground:studio.unlinkImage", "Unlink image {{position}}", { position: position + 1 })}
          </Button>
        </div>
      ))}
    </fieldset>
  )
}
