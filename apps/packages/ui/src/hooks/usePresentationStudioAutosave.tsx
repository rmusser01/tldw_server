import React from "react"

import { tldwClient } from "@/services/tldw/TldwApiClient"
import {
  buildPresentationStudioPatchPayloadFromRecord,
  mergePresentationStudioDraftWithRemote,
  usePresentationStudioStore
} from "@/store/presentation-studio"

const AUTOSAVE_DELAY_MS = 800

const toEtag = (version: number | null | undefined): string | null =>
  typeof version === "number" && Number.isFinite(version) ? `W/"v${version}"` : null

const toErrorMessage = (error: unknown): string =>
  error instanceof Error ? error.message || "autosave_failed" : String(error || "autosave_failed")

export const usePresentationStudioAutosave = (): void => {
  const projectSession = usePresentationStudioStore((state) => state.projectSession)
  const pendingEtag = usePresentationStudioStore((state) =>
    state.isDirty && state.autosaveState === "idle" ? state.etag : null
  )
  const activeSave = React.useRef<symbol | null>(null)

  React.useEffect(() => {
    return () => {
      const state = usePresentationStudioStore.getState()
      if (activeSave.current === state.projectSession && state.autosaveState === "saving") {
        state.setAutosaveState("idle")
      }
      activeSave.current = null
    }
  }, [])

  React.useEffect(() => {
    if (!pendingEtag) return

    const timer = window.setTimeout(async () => {
      const state = usePresentationStudioStore.getState()
      const { projectId, etag } = state
      if (
        !projectId ||
        etag !== pendingEtag ||
        !state.isDirty ||
        state.autosaveState !== "idle" ||
        state.projectSession !== projectSession
      ) {
        return
      }

      activeSave.current = projectSession
      const currentProject = () => {
        const latest = usePresentationStudioStore.getState()
        if (activeSave.current !== projectSession || latest.projectSession !== projectSession)
          return null
        return latest
      }
      let submittedRevision = state.editRevision
      const draft = state.buildPatchPayload()
      state.setAutosaveState("saving")

      try {
        let updated
        try {
          updated = await tldwClient.patchPresentation(projectId, draft, { ifMatch: etag })
        } catch (error) {
          const message = toErrorMessage(error)
          if (!currentProject()) return
          if (!message.includes("412") && !message.includes("precondition_failed")) throw error

          const detail = await tldwClient.getPresentation(projectId)
          const local = currentProject()
          if (!local) return
          if (
            detail.record.id !== projectId ||
            detail.record.content_kind !== "structured_slides"
          ) {
            throw new Error("Structured presentation required")
          }
          if (!detail.etag) throw new Error("Presentation autosave conflict response missing ETag")

          const merged = mergePresentationStudioDraftWithRemote(
            detail.record,
            local.buildPatchPayload()
          )
          submittedRevision = local.editRevision
          local.loadProject(merged, { etag: detail.etag, preserveDirty: true })
          if (!currentProject()) return
          updated = await tldwClient.patchPresentation(
            projectId,
            buildPresentationStudioPatchPayloadFromRecord(merged),
            { ifMatch: detail.etag }
          )
        }

        const local = currentProject()
        if (!local) return
        if (updated.id !== projectId || updated.content_kind !== "structured_slides") {
          throw new Error("Structured presentation required")
        }
        local.markPersisted(toEtag(updated.version), updated, submittedRevision)
      } catch (error) {
        const local = currentProject()
        if (!local) return
        if (local.editRevision !== submittedRevision) {
          local.setAutosaveState("idle")
        } else {
          local.setAutosaveState("error", toErrorMessage(error))
        }
      } finally {
        if (activeSave.current === projectSession) activeSave.current = null
      }
    }, AUTOSAVE_DELAY_MS)

    return () => window.clearTimeout(timer)
  }, [projectSession, pendingEtag])
}
