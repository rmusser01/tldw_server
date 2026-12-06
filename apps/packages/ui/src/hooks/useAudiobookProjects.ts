import { useCallback } from "react"
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query"
import {
  getAudiobookProjects,
  getAudiobookProjectById,
  upsertAudiobookProject,
  deleteAudiobookProject,
  duplicateAudiobookProject,
  markProjectOpened,
  saveAudiobookProjectWithAudio,
  getAudiobookProjectWithAudio,
  serializeChapters,
  createEmptyProject
} from "@/db/dexie/audiobook-projects"
import type { AudiobookProject } from "@/db/dexie/types"
import { useAudiobookStudioStore, type AudioChapter } from "@/store/audiobook-studio"

const PROJECTS_QUERY_KEY = ["audiobook-projects"]
const PROJECT_QUERY_KEY = (id: string) => ["audiobook-project", id]

// The project picker loads one studio book and the page autosaves it from a
// different hook instance. Immutable Blob identity distinguishes a new clip
// even when its type and byte length match the previous recording.
let savedBookAudio: { id: string; byBlob: WeakMap<Blob, Map<string, string>> } | undefined

function rememberBookAudio(
  id: string,
  chapters: AudioChapter[],
  assetIds: Record<string, string>
) {
  const byBlob = new WeakMap<Blob, Map<string, string>>()
  for (const { id: chapterId, audioBlob } of chapters) {
    const assetId = assetIds[chapterId]
    if (!audioBlob || !assetId) continue
    const ids = byBlob.get(audioBlob) ?? new Map<string, string>()
    ids.set(chapterId, assetId)
    byBlob.set(audioBlob, ids)
  }
  savedBookAudio = { id, byBlob }
}

/**
 * Hook for managing audiobook projects list
 */
export function useAudiobookProjects() {
  const queryClient = useQueryClient()

  // Query all projects
  const {
    data: projects = [],
    isLoading,
    error,
    refetch
  } = useQuery<AudiobookProject[]>({
    queryKey: PROJECTS_QUERY_KEY,
    queryFn: getAudiobookProjects
  })

  // Delete project mutation
  const deleteMutation = useMutation({
    mutationFn: deleteAudiobookProject,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: PROJECTS_QUERY_KEY })
    }
  })

  // Duplicate project mutation
  const duplicateMutation = useMutation({
    mutationFn: ({
      id,
      newTitle
    }: {
      id: string
      newTitle?: string
    }) => duplicateAudiobookProject(id, newTitle),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: PROJECTS_QUERY_KEY })
    }
  })

  return {
    projects,
    isLoading,
    error,
    refetch,
    deleteProject: deleteMutation.mutateAsync,
    isDeleting: deleteMutation.isPending,
    duplicateProject: duplicateMutation.mutateAsync,
    isDuplicating: duplicateMutation.isPending
  }
}

/**
 * Hook for managing the current audiobook project
 */
export function useCurrentProject() {
  const queryClient = useQueryClient()

  // Store selectors
  const projectId = useAudiobookStudioStore((s) => s.currentProjectId)
  const rawContent = useAudiobookStudioStore((s) => s.rawContent)
  const chapters = useAudiobookStudioStore((s) => s.chapters)
  const projectTitle = useAudiobookStudioStore((s) => s.projectTitle)
  const projectAuthor = useAudiobookStudioStore((s) => s.projectAuthor)
  const projectDescription = useAudiobookStudioStore((s) => s.projectDescription)
  const projectCoverImageUrl = useAudiobookStudioStore(
    (s) => s.projectCoverImageUrl
  )
  const defaultVoiceConfig = useAudiobookStudioStore((s) => s.defaultVoiceConfig)
  const getTotalDuration = useAudiobookStudioStore((s) => s.getTotalDuration)

  // Store actions
  const setCurrentProjectId = useAudiobookStudioStore((s) => s.setCurrentProjectId)
  const setRawContent = useAudiobookStudioStore((s) => s.setRawContent)
  const setChapters = useAudiobookStudioStore((s) => s.setChapters)
  const setProjectTitle = useAudiobookStudioStore((s) => s.setProjectTitle)
  const setProjectAuthor = useAudiobookStudioStore((s) => s.setProjectAuthor)
  const setProjectDescription = useAudiobookStudioStore(
    (s) => s.setProjectDescription
  )
  const setProjectCoverImageUrl = useAudiobookStudioStore(
    (s) => s.setProjectCoverImageUrl
  )
  const setDefaultVoiceConfig = useAudiobookStudioStore((s) => s.setDefaultVoiceConfig)
  const clearChapters = useAudiobookStudioStore((s) => s.clearChapters)
  const revokeAllAudioUrls = useAudiobookStudioStore((s) => s.revokeAllAudioUrls)

  // Load project from database into store
  const loadProject = useCallback(
    async (id: string) => {
      const saved = await getAudiobookProjectWithAudio(id)
      if (!saved) return false
      const { project, assets } = saved
      const byId = new Map(assets.map((asset) => [asset.id, asset]))

      // Clear existing state
      revokeAllAudioUrls()

      // Set project metadata
      setCurrentProjectId(project.id)
      setProjectTitle(project.title)
      setProjectAuthor(project.author)
      setProjectDescription(project.description || "")
      setProjectCoverImageUrl(project.coverImageUrl || null)
      setRawContent(project.rawContent)
      setDefaultVoiceConfig(project.defaultVoiceConfig)

      // Load chapters with their audio blobs
      const chaptersWithAudio: AudioChapter[] = project.chapters.map((chapter) => {
        const assetId = project.chapterAudioAssetIds?.[chapter.id]
        const audioBlob =
          chapter.status === "completed" && assetId ? byId.get(assetId)?.blob : undefined
        return {
          ...chapter,
          audioBlob,
          audioUrl: audioBlob ? URL.createObjectURL(audioBlob) : undefined
        }
      })

      rememberBookAudio(id, chaptersWithAudio, project.chapterAudioAssetIds ?? {})
      setChapters(chaptersWithAudio)

      // Mark as opened
      await markProjectOpened(id)

      return true
    },
    [
      setCurrentProjectId,
      setProjectTitle,
      setProjectAuthor,
      setProjectDescription,
      setProjectCoverImageUrl,
      setRawContent,
      setDefaultVoiceConfig,
      setChapters,
      revokeAllAudioUrls
    ]
  )

  // Save current store state to database
  const saveProject = useCallback(
    async (id?: string) => {
      const targetId = id || projectId || crypto.randomUUID()
      const now = Date.now()
      const audio = new Map<string, Blob>()
      const unchanged = new Map<string, string>()
      for (const chapter of chapters) {
        if (chapter.status === "completed" && chapter.audioBlob) {
          audio.set(chapter.id, chapter.audioBlob)
          const savedId = savedBookAudio?.id === targetId
            ? savedBookAudio.byBlob.get(chapter.audioBlob)?.get(chapter.id)
            : undefined
          if (savedId) unchanged.set(chapter.id, savedId)
        }
      }
      const assetIds = await saveAudiobookProjectWithAudio({
        id: targetId,
        title: projectTitle,
        author: projectAuthor,
        description: projectDescription || undefined,
        coverImageUrl: projectCoverImageUrl || undefined,
        rawContent,
        chapters: serializeChapters(chapters),
        defaultVoiceConfig,
        totalDuration: getTotalDuration(),
        createdAt: now,
        updatedAt: now
      }, audio, unchanged)
      rememberBookAudio(targetId, chapters, assetIds)
      setCurrentProjectId(targetId)

      // Invalidate queries
      queryClient.invalidateQueries({ queryKey: PROJECTS_QUERY_KEY })
      queryClient.invalidateQueries({ queryKey: PROJECT_QUERY_KEY(targetId) })

      return targetId
    },
    [
      projectId,
      rawContent,
      chapters,
      projectTitle,
      projectAuthor,
      projectDescription,
      projectCoverImageUrl,
      defaultVoiceConfig,
      getTotalDuration,
      setCurrentProjectId,
      queryClient
    ]
  )

  // Create a new empty project
  const createNewProject = useCallback(
    async (title?: string) => {
      // Clear current state
      revokeAllAudioUrls()
      clearChapters()
      setRawContent("")
      setProjectTitle(title || "Untitled Audiobook")
      setProjectAuthor("")
      setProjectDescription("")
      setProjectCoverImageUrl(null)
      setDefaultVoiceConfig({})

      // Create new project in DB
      const newProject = createEmptyProject(title)
      await upsertAudiobookProject(newProject)
      setCurrentProjectId(newProject.id)

      // Invalidate queries
      queryClient.invalidateQueries({ queryKey: PROJECTS_QUERY_KEY })

      return newProject.id
    },
    [
      clearChapters,
      setRawContent,
      setProjectTitle,
      setProjectAuthor,
      setProjectDescription,
      setProjectCoverImageUrl,
      setDefaultVoiceConfig,
      setCurrentProjectId,
      revokeAllAudioUrls,
      queryClient
    ]
  )

  // Check if there are unsaved changes
  const hasUnsavedChanges = useCallback(async () => {
    if (!projectId) return rawContent.length > 0 || chapters.length > 0

    const saved = await getAudiobookProjectById(projectId)
    if (!saved) return true

    // Simple check: compare serialized chapters length and raw content
    if (saved.rawContent !== rawContent) return true
    if (saved.chapters.length !== chapters.length) return true
    if (saved.title !== projectTitle) return true
    if (saved.author !== projectAuthor) return true
    if ((saved.description || "") !== projectDescription) return true
    if ((saved.coverImageUrl || "") !== (projectCoverImageUrl || "")) return true

    return false
  }, [
    projectId,
    rawContent,
    chapters,
    projectTitle,
    projectAuthor,
    projectDescription,
    projectCoverImageUrl
  ])

  return {
    projectId,
    loadProject,
    saveProject,
    createNewProject,
    hasUnsavedChanges
  }
}
