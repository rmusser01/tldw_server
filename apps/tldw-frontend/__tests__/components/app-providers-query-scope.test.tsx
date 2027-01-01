import React from 'react'
import { useQuery } from '@tanstack/react-query'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { getQueryClient } from '@/services/query-client'
import type { TldwConfig } from '@/services/tldw/TldwApiClient'
import { AppProviders } from '@web/components/AppProviders'
import { getSessionAccessToken } from '@web/lib/authStorage'

vi.mock('@/hooks/useTheme', () => ({ useTheme: () => ({ antdTheme: {} }) }))
vi.mock('@/hooks/useSplashScreen', () => ({ useSplashScreen: () => ({ visible: false }) }))
vi.mock('react-i18next', () => ({ useTranslation: () => ({ i18n: { language: 'en', dir: () => 'ltr' }, t: (key: string) => key }) }))
vi.mock('@/components/Common/PageAssistProvider', () => ({ PageAssistProvider: ({ children }: React.PropsWithChildren) => children }))
vi.mock('@/context/demo-mode', () => ({ DemoModeProvider: ({ children }: React.PropsWithChildren) => children }))
vi.mock('@/context/FontSizeProvider', () => ({ FontSizeProvider: ({ children }: React.PropsWithChildren) => children }))
vi.mock('@web/components/ui/ToastProvider', () => ({ ToastProvider: ({ children }: React.PropsWithChildren) => children }))

const queryKey = ['integrations', 'personal', 'overview']
const token = (sub: string, version: number) => `fixture.${btoa(JSON.stringify({sub, version}))}.fixture`
const first: TldwConfig = { serverUrl: 'https://first.example.test', authMode: 'multi-user', accessToken: token('one', 1), orgId: 1 }
const keyConnection: TldwConfig = { serverUrl: first.serverUrl, authMode: 'single-user', apiKey: 'fixture-key-one' }

function switchConnection(previous: TldwConfig, next: TldwConfig) {
  act(() => { window.dispatchEvent(new StorageEvent('storage', {
    key: 'tldwConfig', oldValue: JSON.stringify(previous), newValue: JSON.stringify(next),
  })) })
}

function PersonalOverview({ load }: { load: (signal: AbortSignal) => Promise<string> }) {
  const result = useQuery({ queryKey, queryFn: ({ signal }) => load(signal), staleTime: 60_000 })
  return <output>{result.data ?? 'Loading overview'}</output>
}

afterEach(() => { cleanup(); getQueryClient().clear(); localStorage.clear() })

it.each([
  ['account', first, { ...first, accessToken: token('two', 1) }],
  ['server', first, { ...first, serverUrl: 'https://second.example.test' }],
  ['organization', first, { ...first, orgId: 2 }],
  ['API key', keyConnection, { ...keyConnection, apiKey: 'fixture-key-two' }],
] as const)('replaces the mounted, fresh overview after the %s changes', async (_kind, previous, next) => {
  const priorClient = getQueryClient()
  const load = vi.fn().mockResolvedValueOnce('First overview').mockResolvedValue('Second overview')
  render(<AppProviders><PersonalOverview load={load} /></AppProviders>)
  await screen.findByText('First overview')

  switchConnection(previous, next)
  expect(screen.queryByText('First overview')).toBeNull()
  await screen.findByText('Second overview')
  expect(priorClient.getQueryData(queryKey)).toBeUndefined()
  expect(getQueryClient().getQueryData(queryKey)).toBe('Second overview')
})

it('retires a held request across a switch away and back', async () => {
  let release!: (value: string) => void
  const held = new Promise<string>(resolve => { release = resolve })
  const second = { ...first, orgId: 2 }
  const load = vi.fn<(signal: AbortSignal) => Promise<string>>()
    .mockReturnValueOnce(held).mockResolvedValueOnce('Second overview').mockResolvedValueOnce('Fresh first overview')
  render(<AppProviders><PersonalOverview load={load} /></AppProviders>)
  await waitFor(() => expect(load).toHaveBeenCalledTimes(1))
  const priorSignal = load.mock.calls[0][0]

  switchConnection(first, second)
  await screen.findByText('Second overview')
  switchConnection(second, first)
  await screen.findByText('Fresh first overview')
  expect(priorSignal.aborted).toBe(true)
  await act(async () => { release('Stale first overview'); await held })
  expect(getQueryClient().getQueryData(queryKey)).toBe('Fresh first overview')
  expect(screen.queryByText('Stale first overview')).toBeNull()
})

it('preserves a fresh overview across token rotation for the same principal', async () => {
  const current = getQueryClient()
  const load = vi.fn().mockResolvedValue('First overview')
  render(<AppProviders><PersonalOverview load={load} /></AppProviders>)
  await screen.findByText('First overview')
  switchConnection(first, { ...first, accessToken: token('one', 2), refreshToken: 'rotated-fixture' })
  expect(getQueryClient()).toBe(current)
  expect(screen.getByText('First overview')).toBeInTheDocument()
  expect(load).toHaveBeenCalledTimes(1)
})

it('retires a legacy WebUI session changed in another tab and preserves same-principal rotation', async () => {
  const change = (previous: string | null, next: string | null) => {
    if (next) localStorage.setItem('access_token', next)
    else localStorage.removeItem('access_token')
    act(() => { window.dispatchEvent(new StorageEvent('storage', { key: 'access_token', oldValue: previous, newValue: next })) })
  }
  const start = token('one', 1)
  const rotated = token('one', 2)
  localStorage.setItem('access_token', start)
  expect(getSessionAccessToken() === start).toBe(true)
  const load = vi.fn().mockResolvedValueOnce('First overview').mockResolvedValue('Second overview')
  render(<AppProviders><PersonalOverview load={load} /></AppProviders>)
  await screen.findByText('First overview')
  change(start, rotated)
  expect(load).toHaveBeenCalledTimes(1)
  change(rotated, token('two', 1))
  expect(screen.queryByText('First overview')).toBeNull()
  await screen.findByText('Second overview')
})

it('retires a legacy API key change only when the saved connection uses legacy credentials', () => {
  const changeKey = () => window.dispatchEvent(new StorageEvent('storage', {
    key: 'apiKey', oldValue: 'first-fixture-key', newValue: 'second-fixture-key',
  }))
  getSessionAccessToken()
  const initial = getQueryClient()
  initial.setQueryData(queryKey, 'Saved overview')
  changeKey()
  expect(getQueryClient().getQueryData(queryKey)).toBeUndefined()
  localStorage.setItem('tldwConfig', JSON.stringify(first))
  const canonical = getQueryClient()
  canonical.setQueryData(queryKey, 'Canonical overview')
  changeKey()
  expect(getQueryClient()).toBe(canonical)
  expect(canonical.getQueryData(queryKey)).toBe('Canonical overview')
})
