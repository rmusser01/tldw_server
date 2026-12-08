/**
 * Utility for serializing/deserializing media filter state to/from URL search params.
 * Enables bookmarkable filtered views and browser back/forward navigation.
 */

import type { MediaSortBy, MediaSearchMode, MediaSearchField, MediaBoostFields } from './mediaSearchRequest'
import type { MetadataMatchMode, MetadataSearchFilter } from './mediaMetadataSearchRequest'

/** Filter state that can be serialized to URL params. */
export interface MediaFilterParams {
  q?: string
  types?: string[]
  keywords?: string[]
  excludeKeywords?: string[]
  sort?: MediaSortBy
  dateStart?: string | null
  dateEnd?: string | null
  searchMode?: MediaSearchMode
  exactPhrase?: string
  fields?: MediaSearchField[]
  boostFields?: MediaBoostFields
  metadataFilters?: MetadataSearchFilter[]
  metadataMatchMode?: MetadataMatchMode
  collection?: string | null
  favoritesOnly?: boolean
  view?: 'inspector' | 'compare'
  page?: number
  pageSize?: number
}

const PARAM_KEYS = {
  q: 'q',
  types: 'types',
  keywords: 'kw',
  excludeKeywords: 'exkw',
  sort: 'sort',
  dateStart: 'from',
  dateEnd: 'to',
  searchMode: 'mode',
  exactPhrase: 'exact',
  fields: 'fields',
  boostTitle: 'bt',
  boostContent: 'bc',
  metadataFilters: 'mf',
  metadataMatchMode: 'mm',
  collection: 'collection',
  favoritesOnly: 'fav',
  view: 'view',
  page: 'page',
  pageSize: 'size'
} as const

/** Parse filter state from URL search params. */
export function parseMediaFilterParams(search: string): MediaFilterParams {
  const params = new URLSearchParams(search)
  const result: MediaFilterParams = {}

  const q = params.get(PARAM_KEYS.q)
  if (q) result.q = q

  const types = params.get(PARAM_KEYS.types)
  if (types) result.types = types.split(',').filter(Boolean)

  const kw = params.get(PARAM_KEYS.keywords)
  if (kw) result.keywords = kw.split(',').filter(Boolean)

  const exkw = params.get(PARAM_KEYS.excludeKeywords)
  if (exkw) result.excludeKeywords = exkw.split(',').filter(Boolean)

  const sort = params.get(PARAM_KEYS.sort) as MediaSortBy | null
  if (sort && ['relevance', 'date_desc', 'date_asc', 'title_asc', 'title_desc'].includes(sort)) {
    result.sort = sort
  }

  const dateStart = params.get(PARAM_KEYS.dateStart)
  if (dateStart) result.dateStart = dateStart

  const dateEnd = params.get(PARAM_KEYS.dateEnd)
  if (dateEnd) result.dateEnd = dateEnd

  const mode = params.get(PARAM_KEYS.searchMode) as MediaSearchMode | null
  if (mode && (mode === 'full_text' || mode === 'metadata' || mode === 'semantic')) {
    result.searchMode = mode
  }

  const exact = params.get(PARAM_KEYS.exactPhrase)
  if (exact) result.exactPhrase = exact

  const fields = params.get(PARAM_KEYS.fields)
  if (fields) result.fields = fields.split(',').filter(Boolean) as MediaSearchField[]

  const boostTitle = params.get(PARAM_KEYS.boostTitle)
  const boostContent = params.get(PARAM_KEYS.boostContent)
  if (boostTitle || boostContent) {
    const titleNum = boostTitle ? Number(boostTitle) : 2
    const contentNum = boostContent ? Number(boostContent) : 1
    if (Number.isFinite(titleNum) && titleNum > 0 && Number.isFinite(contentNum) && contentNum > 0) {
      result.boostFields = { title: titleNum, content: contentNum }
    }
  }

  const rawMetaFilters = params.get(PARAM_KEYS.metadataFilters)
  if (rawMetaFilters) {
    try {
      const parsed = JSON.parse(rawMetaFilters)
      if (Array.isArray(parsed)) {
        const sanitized = parsed
          .filter(
            (row): row is { field: string; op: string; value: string } =>
              Boolean(row && typeof row === 'object' && typeof row.field === 'string' && typeof row.op === 'string')
          )
          .map((row, idx) => ({
            id: `url-mf-${idx}`,
            field: row.field as MetadataSearchFilter['field'],
            op: row.op as MetadataSearchFilter['op'],
            value: typeof row.value === 'string' ? row.value : ''
          }))
        if (sanitized.length > 0) {
          result.metadataFilters = sanitized
        }
      }
    } catch {
      // ignore malformed URL metadata filter JSON
    }
  }

  const mm = params.get(PARAM_KEYS.metadataMatchMode)
  if (mm === 'all' || mm === 'any') {
    result.metadataMatchMode = mm
  }

  const collection = params.get(PARAM_KEYS.collection)
  if (collection) result.collection = collection

  if (params.get(PARAM_KEYS.favoritesOnly) === '1') {
    result.favoritesOnly = true
  }

  const view = params.get(PARAM_KEYS.view)
  if (view === 'compare' || view === 'inspector') {
    result.view = view
  }

  const page = params.get(PARAM_KEYS.page)
  if (page) {
    const n = parseInt(page, 10)
    if (n > 0) result.page = n
  }

  const size = params.get(PARAM_KEYS.pageSize)
  if (size) {
    const n = parseInt(size, 10)
    if ([20, 50, 100].includes(n)) result.pageSize = n
  }

  return result
}

/** Build URL search string from filter state. Preserves existing non-filter params (like `id`). */
export function buildMediaFilterSearch(
  currentSearch: string,
  filters: MediaFilterParams
): string {
  const params = new URLSearchParams(currentSearch)

  // Set or delete each param
  const setOrDelete = (key: string, value: string | null | undefined) => {
    if (value && value.length > 0) {
      params.set(key, value)
    } else {
      params.delete(key)
    }
  }

  setOrDelete(PARAM_KEYS.q, filters.q || undefined)
  setOrDelete(PARAM_KEYS.types, filters.types?.length ? filters.types.join(',') : undefined)
  setOrDelete(PARAM_KEYS.keywords, filters.keywords?.length ? filters.keywords.join(',') : undefined)
  setOrDelete(PARAM_KEYS.excludeKeywords, filters.excludeKeywords?.length ? filters.excludeKeywords.join(',') : undefined)
  setOrDelete(PARAM_KEYS.sort, filters.sort !== 'relevance' ? filters.sort : undefined)
  setOrDelete(PARAM_KEYS.dateStart, filters.dateStart || undefined)
  setOrDelete(PARAM_KEYS.dateEnd, filters.dateEnd || undefined)
  setOrDelete(PARAM_KEYS.searchMode, filters.searchMode && filters.searchMode !== 'full_text' ? filters.searchMode : undefined)
  setOrDelete(PARAM_KEYS.exactPhrase, filters.exactPhrase || undefined)
  setOrDelete(PARAM_KEYS.fields, filters.fields?.length ? filters.fields.join(',') : undefined)
  setOrDelete(
    PARAM_KEYS.boostTitle,
    filters.boostFields ? String(filters.boostFields.title) : undefined
  )
  setOrDelete(
    PARAM_KEYS.boostContent,
    filters.boostFields ? String(filters.boostFields.content) : undefined
  )
  const nonEmptyMetaFilters = (filters.metadataFilters || []).filter((f) => f.value.trim().length > 0)
  setOrDelete(
    PARAM_KEYS.metadataFilters,
    filters.searchMode === 'metadata' && nonEmptyMetaFilters.length > 0
      ? JSON.stringify(
          nonEmptyMetaFilters.map(({ field, op, value }) => ({ field, op, value }))
        )
      : undefined
  )
  setOrDelete(
    PARAM_KEYS.metadataMatchMode,
    filters.searchMode === 'metadata' && filters.metadataMatchMode && filters.metadataMatchMode !== 'all'
      ? filters.metadataMatchMode
      : undefined
  )
  setOrDelete(PARAM_KEYS.collection, filters.collection || undefined)
  setOrDelete(PARAM_KEYS.favoritesOnly, filters.favoritesOnly ? '1' : undefined)
  if (filters.view !== undefined) {
    setOrDelete(PARAM_KEYS.view, filters.view === 'compare' ? 'compare' : undefined)
  }
  setOrDelete(PARAM_KEYS.page, filters.page && filters.page > 1 ? String(filters.page) : undefined)
  setOrDelete(PARAM_KEYS.pageSize, filters.pageSize && filters.pageSize !== 20 ? String(filters.pageSize) : undefined)

  const serialized = params.toString()
  return serialized ? `?${serialized}` : ''
}

/** Check if URL contains any filter params. */
export function hasMediaFilterParams(search: string): boolean {
  const params = new URLSearchParams(search)
  return Object.values(PARAM_KEYS).some((key) => params.has(key))
}
