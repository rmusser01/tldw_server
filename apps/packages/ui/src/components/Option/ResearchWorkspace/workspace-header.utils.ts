import type {
  SavedWorkspace,
  WorkspaceCollection,
  WorkspaceSource
} from "@/types/workspace"

export interface WorkspaceCollectionGroup {
  id: string
  name: string
  collection: WorkspaceCollection | null
  workspaces: SavedWorkspace[]
}

export interface WorkspaceTemplatePreset {
  id: string
  label: string
  workspaceName: string
  noteTitle: string
  noteContent: string
  keywords: string[]
  sourceChecklist: string[]
  suggestedPrompts: string[]
  studioRecommendations: string[]
  nextSteps: string[]
}

export const WORKSPACE_TEMPLATE_PRESETS: WorkspaceTemplatePreset[] = [
  {
    id: "literature_review",
    label: "Literature Review",
    workspaceName: "Literature Review Workspace",
    noteTitle: "Literature Review Plan",
    noteContent:
      "Research goal:\n\nKey questions:\n- \n\nEvidence matrix:\n- Claim:\n- Supporting sources:\n- Contradictions:\n\nNext actions:\n- ",
    keywords: ["literature", "evidence", "synthesis"],
    sourceChecklist: [
      "Add core papers, prior reviews, and recent contradictory studies.",
      "Tag sources by method, population, and evidence strength.",
      "Flag gaps where the current source set cannot support a claim."
    ],
    suggestedPrompts: [
      "Compare the strongest and weakest evidence across selected sources.",
      "Identify claims that need another source before synthesis.",
      "Draft a short literature gap summary with cited support."
    ],
    studioRecommendations: [
      "Literature matrix",
      "Evidence synthesis",
      "Research gap brief"
    ],
    nextSteps: [
      "Import at least three seed sources.",
      "Group sources by theme before drafting the synthesis.",
      "Review contradictions before exporting the final brief."
    ]
  },
  {
    id: "interview_analysis",
    label: "Interview Analysis",
    workspaceName: "Interview Analysis Workspace",
    noteTitle: "Interview Findings",
    noteContent:
      "Participants:\n- \n\nThemes:\n1. \n2. \n3. \n\nQuotations to verify:\n- \n\nOpen follow-ups:\n- ",
    keywords: ["interviews", "qualitative", "themes"],
    sourceChecklist: [
      "Add interview transcripts, notes, or recordings for each participant.",
      "Tag sources by participant segment, session date, and confidence.",
      "Separate direct quotes from moderator notes before synthesis."
    ],
    suggestedPrompts: [
      "Summarize recurring themes and unresolved follow-ups.",
      "Extract representative quotes for each major theme.",
      "List contradictions between participant segments."
    ],
    studioRecommendations: [
      "Theme synthesis",
      "Quote table",
      "Follow-up question list"
    ],
    nextSteps: [
      "Import transcripts or interview notes.",
      "Create tags for participant groups and research questions.",
      "Verify sensitive quotes before sharing or exporting."
    ]
  },
  {
    id: "product_brief",
    label: "Product Brief",
    workspaceName: "Product Brief Workspace",
    noteTitle: "Product Brief Draft",
    noteContent:
      "Problem statement:\n\nTarget user:\n\nCore requirements:\n- \n\nRisks and unknowns:\n- \n\nLaunch checklist:\n- ",
    keywords: ["product", "brief", "launch"],
    sourceChecklist: [
      "Add customer evidence, competitive references, and internal decisions.",
      "Tag sources by user segment, business priority, and release risk.",
      "Mark assumptions that still need validation."
    ],
    suggestedPrompts: [
      "Draft a decision-ready product brief from the selected sources.",
      "Summarize launch risks and the evidence behind each one.",
      "Turn source notes into measurable product requirements."
    ],
    studioRecommendations: [
      "Executive brief",
      "Requirements summary",
      "Risk register"
    ],
    nextSteps: [
      "Import customer and market evidence.",
      "Link decisions to supporting sources before review.",
      "Export the brief after risks and assumptions are resolved."
    ]
  }
]

const formatWorkspaceTemplateBulletList = (items: string[]): string =>
  items.map((item) => `- ${item}`).join("\n")

const formatWorkspaceTemplateChecklist = (items: string[]): string =>
  items.map((item) => `- [ ] ${item}`).join("\n")

export const buildWorkspaceTemplateNoteContent = (
  template: WorkspaceTemplatePreset
): string =>
  [
    template.noteContent.trim(),
    "## Source checklist",
    formatWorkspaceTemplateChecklist(template.sourceChecklist),
    "## Suggested prompts",
    formatWorkspaceTemplateBulletList(template.suggestedPrompts),
    "## Studio recommendations",
    formatWorkspaceTemplateBulletList(template.studioRecommendations),
    "## Next steps",
    formatWorkspaceTemplateChecklist(template.nextSteps)
  ].join("\n\n")

const getTimeDelta = (date: Date, now: Date): number => {
  return Math.max(0, now.getTime() - date.getTime())
}

export const formatWorkspaceLastAccessed = (
  lastAccessedAt: Date,
  now: Date = new Date()
): string => {
  const deltaMs = getTimeDelta(lastAccessedAt, now)
  const minute = 60 * 1000
  const hour = 60 * minute
  const day = 24 * hour
  const week = 7 * day

  if (deltaMs < minute) return "just now"
  if (deltaMs < hour) return `${Math.floor(deltaMs / minute)}m ago`
  if (deltaMs < day) return `${Math.floor(deltaMs / hour)}h ago`
  if (deltaMs < week) return `${Math.floor(deltaMs / day)}d ago`

  return new Intl.DateTimeFormat(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric"
  }).format(lastAccessedAt)
}

export const filterSavedWorkspaces = (
  workspaces: SavedWorkspace[],
  query: string
): SavedWorkspace[] => {
  const normalizedQuery = query.trim().toLowerCase()
  if (!normalizedQuery) return workspaces

  return workspaces.filter((workspace) => {
    const haystack = `${workspace.name} ${workspace.tag}`.toLowerCase()
    return haystack.includes(normalizedQuery)
  })
}

export const groupWorkspacesByCollection = (
  collections: WorkspaceCollection[],
  workspaces: SavedWorkspace[]
): WorkspaceCollectionGroup[] => {
  const collectionGroups = collections.map<WorkspaceCollectionGroup>((collection) => ({
    id: collection.id,
    name: collection.name,
    collection,
    workspaces: []
  }))
  const groupsById = new Map(
    collectionGroups.map((group) => [group.id, group] as const)
  )
  const unassignedGroup: WorkspaceCollectionGroup = {
    id: "unassigned",
    name: "Unassigned",
    collection: null,
    workspaces: []
  }

  for (const workspace of workspaces) {
    if (!workspace.collectionId) {
      unassignedGroup.workspaces.push(workspace)
      continue
    }

    const group = groupsById.get(workspace.collectionId)
    if (!group) {
      unassignedGroup.workspaces.push(workspace)
      continue
    }

    group.workspaces.push(workspace)
  }

  return [...collectionGroups, unassignedGroup]
}

const toDateStamp = (date: Date): string => {
  const year = date.getUTCFullYear()
  const month = String(date.getUTCMonth() + 1).padStart(2, "0")
  const day = String(date.getUTCDate()).padStart(2, "0")
  return `${year}${month}${day}`
}

const toIsoDate = (date: Date): string => {
  const year = date.getUTCFullYear()
  const month = String(date.getUTCMonth() + 1).padStart(2, "0")
  const day = String(date.getUTCDate()).padStart(2, "0")
  return `${year}-${month}-${day}`
}

const escapeBibtexText = (value: string): string => {
  return value
    .replace(/\\/g, "\\textbackslash{}")
    .replace(/[{}]/g, "")
    .replace(/([%&#$_])/g, "\\$1")
    .replace(/\s+/g, " ")
    .trim()
}

const escapeBibtexUrl = (value: string): string => {
  return value
    .replace(/[{}]/g, "")
    .replace(/%/g, "\\%")
    .replace(/\s+/g, "")
    .trim()
}

const parseSourceDate = (value: unknown): Date | null => {
  if (value instanceof Date && !Number.isNaN(value.getTime())) return value
  if (typeof value === "string" || typeof value === "number") {
    const parsed = new Date(value)
    if (!Number.isNaN(parsed.getTime())) return parsed
  }
  return null
}

const resolveBibtexEntryType = (source: WorkspaceSource): string => {
  const url = (source.url || "").toLowerCase()
  const title = (source.title || "").toLowerCase()
  if (
    url.includes("arxiv.org") ||
    url.includes("doi.org") ||
    url.includes("pubmed") ||
    url.includes("biorxiv") ||
    url.includes("medrxiv") ||
    source.type === "pdf"
  ) {
    return "article"
  }
  if (source.type === "website" || Boolean(source.webCapture) || url.startsWith("http")) {
    return "online"
  }
  if (title.includes("book") || source.type === "document") {
    return "misc"
  }
  return "misc"
}

const toSlug = (value: string): string => {
  const normalized = value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
  return normalized || "workspace"
}

const toBibtexKeyChunk = (value: string): string => {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "").slice(0, 20) || "source"
}

export const createWorkspaceBibtexFilename = (
  workspaceName: string,
  now: Date = new Date()
): string => {
  return `${toSlug(workspaceName)}-citations-${toDateStamp(now)}.bib`
}

export const buildWorkspaceBibtex = (
  sources: WorkspaceSource[],
  options?: {
    workspaceTag?: string
    now?: Date
  }
): string => {
  const now = options?.now || new Date()
  const workspaceTagChunk = toBibtexKeyChunk(options?.workspaceTag || "workspace")
  const usedKeys = new Set<string>()

  const entries = sources.map((source) => {
    const sourceRecord = source as WorkspaceSource & {
      authors?: string[] | string
      author?: string
      doi?: string
      journal?: string
      venue?: string
      publisher?: string
    }
    const pubDate = parseSourceDate(source.sourceCreatedAt)
    const accessDate = parseSourceDate(source.addedAt) || now
    const yearDate = pubDate || accessDate
    const year = yearDate.getUTCFullYear()
    const titleSlug = toBibtexKeyChunk(source.title.split(/\s+/).slice(0, 2).join(""))
    const baseKey = `${titleSlug || workspaceTagChunk}${year}m${source.mediaId}`
    let key = baseKey
    let suffix = 2
    while (usedKeys.has(key)) {
      key = `${baseKey}_${suffix}`
      suffix += 1
    }
    usedKeys.add(key)

    const entryType = resolveBibtexEntryType(source)
    const fields: string[] = [`  title = {${escapeBibtexText(source.title)}}`]

    const rawAuthor = Array.isArray(sourceRecord.authors)
      ? sourceRecord.authors.filter(Boolean).join(" and ")
      : typeof sourceRecord.authors === "string"
        ? sourceRecord.authors
        : typeof sourceRecord.author === "string"
          ? sourceRecord.author
          : ""
    if (rawAuthor.trim()) {
      fields.push(`  author = {${escapeBibtexText(rawAuthor)}}`)
    }

    fields.push(`  year = {${year}}`)

    const venue = sourceRecord.journal || sourceRecord.venue || ""
    if (venue.trim()) {
      fields.push(`  journal = {${escapeBibtexText(venue)}}`)
    }
    if (sourceRecord.publisher && sourceRecord.publisher.trim()) {
      fields.push(`  publisher = {${escapeBibtexText(sourceRecord.publisher)}}`)
    }
    const doiMatch =
      sourceRecord.doi?.trim() ||
      (source.url?.match(/10\.\d{4,9}\/[-._;()/:A-Za-z0-9]+/)?.[0] ?? "")
    if (doiMatch) {
      fields.push(`  doi = {${escapeBibtexUrl(doiMatch)}}`)
    }

    fields.push(
      `  note = {${escapeBibtexText(`media_id=${source.mediaId}; type=${source.type}`)}}`
    )

    if (source.url && source.url.trim().length > 0) {
      fields.push(`  url = {${escapeBibtexUrl(source.url)}}`)
      fields.push(`  urldate = {${toIsoDate(accessDate)}}`)
    }

    return `@${entryType}{${key},\n${fields.join(",\n")}\n}`
  })

  return entries.join("\n\n")
}
