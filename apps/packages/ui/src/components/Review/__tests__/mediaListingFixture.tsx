import React, { type ReactElement } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render } from '@testing-library/react'
import type { MediaResultItem } from '@/components/Media/types'

export function renderWithMediaQuery(element: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } })
  return render(element, {
    wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  })
}

export function mediaDetailFixture(id: string) {
  return {
    media_id: Number(id),
    source: { title: `Media ${id}`, type: 'document' },
    content: { text: `Content for ${id}` }
  }
}

export function mediaListingPage(path: string, rows: MediaResultItem[]) {
  const params = new URL(path, 'http://localhost').searchParams
  const page = Number(params.get('page') ?? 1)
  const pageSize = Number(params.get('results_per_page') ?? 20)
  const start = (page - 1) * pageSize
  const items = rows.slice(start, start + pageSize).map(row => ({
    ...row.raw,
    id: row.id,
    title: row.title,
    type: row.meta?.type,
    snippet: row.snippet,
    keywords: row.keywords
  }))
  return {
    items,
    pagination: { page, results_per_page: pageSize, total_items: rows.length, total_pages: Math.ceil(rows.length / pageSize) }
  }
}
