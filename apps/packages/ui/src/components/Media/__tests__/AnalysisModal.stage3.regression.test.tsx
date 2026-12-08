import React from 'react'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AnalysisModal } from '../AnalysisModal'

const mocks = vi.hoisted(() => ({
  handledPromises: [] as Promise<unknown>[],
  bgRequest: vi.fn(),
  bgStream: vi.fn(),
  getChatModels: vi.fn(),
  resolveApiProviderForModel: vi.fn(),
  messageSuccess: vi.fn(),
  messageError: vi.fn(),
  messageWarning: vi.fn(),
  messageInfo: vi.fn(),
  setSelectedModel: vi.fn()
}))

const state = vi.hoisted(() => ({
  selectedModel: undefined as string | undefined
}))

vi.mock('@/services/tldw/quick-ingest-authority', () => ({
  useQuickIngestAuthority: () => 'owned-analysis',
  quickIngestAuthority: { capture: () => ({ authorityRevision: 1,
    requestScope: { config: { serverUrl: 'http://owned-server', authMode: 'multi-user', expectedUserId: 'alice' } },
    signal: new AbortController().signal, assertCurrent: () => {} }) }
}))

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallbackOrOptions?: string | { defaultValue?: string; version?: number },
    ) => {
      if (typeof fallbackOrOptions === "string") return fallbackOrOptions;
      return (fallbackOrOptions?.defaultValue || key).replace(
        "{{version}}",
        String(fallbackOrOptions?.version ?? ""),
      );
    },
  }),
}));

vi.mock('antd', async (importOriginal) => {
  const actual = await importOriginal<typeof import('antd')>()

  const Modal = ({ open, title, onCancel, footer, children }: any) => {
    if (!open) return null
    return (
      <div data-testid="analysis-modal">
        <h2>{title}</h2>
        <button type="button" onClick={onCancel}>
          Close
        </button>
        <div>{children}</div>
        <div>{footer}</div>
      </div>
    )
  }

  const Button = ({
    children,
    onClick,
    disabled,
    loading,
    danger: _danger,
    type: _type,
    ...rest
  }: any) => (
    <button
      type="button"
      onClick={(event) => {
        const result = onClick?.(event)
        if (result?.then) mocks.handledPromises.push(result)
      }}
      disabled={Boolean(disabled || loading)}
      data-loading={loading ? 'true' : 'false'}
      {...rest}
    >
      {children}
    </button>
  )

  const SelectComponent = ({ value, onChange, children, ...rest }: any) => (
    <select
      aria-label={rest['aria-label'] || 'Model'}
      data-selected-value={value || ''}
      value={value || ''}
      onChange={(event) => onChange?.(event.target.value)}
    >
      {children}
    </select>
  )
  ;(SelectComponent as any).Option = ({ value, children }: any) => (
    <option value={value}>{children}</option>
  )

  const TextArea = ({ value, onChange, ...rest }: any) => (
    <textarea
      aria-label={rest['aria-label']}
      value={value}
      onChange={(event) => onChange?.(event)}
      placeholder={rest.placeholder}
      readOnly={rest.readOnly}
    />
  )

  return {
    ...actual,
    Modal,
    Button,
    Select: SelectComponent,
    Input: { TextArea },
    Spin: () => <div>spinner</div>
  }
})

vi.mock('@plasmohq/storage', () => ({
  Storage: class {
    async get() {
      return null
    }
    async set() {
      return
    }
  }
}))

vi.mock('@/hooks/chat/useSelectedModel', () => ({
  useSelectedModel: () => ({ selectedModel: state.selectedModel, setSelectedModel: mocks.setSelectedModel })
}))

vi.mock('@/services/background-proxy', () => ({
  bgRequest: mocks.bgRequest,
  bgStream: mocks.bgStream
}))

vi.mock('@/services/tldw', () => ({
  tldwModels: {
    getChatModels: mocks.getChatModels
  }
}))

vi.mock('@/utils/resolve-api-provider', async (importOriginal) => ({
  ...await importOriginal<typeof import('@/utils/resolve-api-provider')>(),
  resolveApiProviderForModel: mocks.resolveApiProviderForModel
}))

vi.mock('@/hooks/useAntdMessage', () => ({
  useAntdMessage: () => ({
    success: mocks.messageSuccess,
    error: mocks.messageError,
    warning: mocks.messageWarning,
    info: mocks.messageInfo
  })
}))

const streamChunk = (text: string) =>
  `data: ${JSON.stringify({ tldw_media_source_sha256: "a".repeat(64), choices: [{ delta: { content: text } }] })}`

describe('AnalysisModal stage 3 regression coverage', () => {
  beforeEach(() => {
    mocks.handledPromises.length = 0
    mocks.bgRequest.mockReset()
    mocks.bgStream.mockReset()
    mocks.getChatModels.mockReset()
    mocks.resolveApiProviderForModel.mockReset()
    mocks.messageSuccess.mockReset()
    mocks.messageError.mockReset()
    mocks.messageWarning.mockReset()
    mocks.messageInfo.mockReset()
    mocks.setSelectedModel.mockReset()
    state.selectedModel = undefined

    mocks.getChatModels.mockResolvedValue([{ id: 'test-model', name: 'Test model' }])
    mocks.resolveApiProviderForModel.mockResolvedValue(undefined)
  })

  it('leads with outcomes, keeps prompts in Advanced, and reveals saved analysis', async () => {
    mocks.bgStream.mockImplementation(async function* () {
      yield streamChunk('Reviewed key claims')
    })
    mocks.bgRequest.mockResolvedValue({
      processing: { analysis: 'Reviewed key claims' },
      versions: [
        { version_number: 3, analysis_content: 'Reviewed key claims' },
      ],
    })
    render(
      <AnalysisModal
        open
        onClose={vi.fn()}
        mediaId={42}
      />,
    )
    expect(screen.getByRole('button', { name: 'Summary' })).toBeVisible()
    fireEvent.click(screen.getByRole('button', { name: 'Key takeaways' }))
    expect(screen.queryByLabelText('System Prompt')).not.toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: 'Save prompt defaults' }),
    ).toBeVisible()
    await waitFor(() =>
      expect(
        screen.getByRole('button', { name: 'Generate Analysis' }),
      ).toBeEnabled(),
    )
    fireEvent.click(screen.getByRole('button', { name: 'Generate Analysis' }))
    expect(await screen.findByText('Saved analysis · version 3')).toBeVisible()
    expect(screen.getByDisplayValue('Reviewed key claims')).toBeVisible()
  })

  it('uses the persisted selected model while the catalog is still loading', async () => {
    state.selectedModel = 'tldw:custom-openai-api:local-uat-chat'
    mocks.getChatModels.mockImplementation(() => new Promise(() => undefined))
    mocks.bgStream.mockImplementation(() =>
      (async function* () {
        yield streamChunk('Generated analysis')
        yield 'data: [DONE]'
      })()
    )
    mocks.bgRequest.mockResolvedValue({ processing: { analysis: 'Generated analysis' } })

    render(
      <AnalysisModal
        open
        onClose={vi.fn()}
        mediaId={42}
        onAnalysisGenerated={vi.fn()}
      />
    )

    const generateButton = screen.getByRole('button', {
      name: 'Generate Analysis'
    })
    expect(generateButton).not.toBeDisabled()
    fireEvent.click(generateButton)

    await waitFor(() => {
      expect(mocks.bgStream).toHaveBeenCalledWith(
        expect.objectContaining({
          body: expect.objectContaining({
            model: 'custom-openai-api:local-uat-chat'
          })
        })
      )
    })
  })

  it('normalizes a JSON-serialized persisted model before generation', async () => {
    state.selectedModel = '"tldw:custom-openai-api:local-uat-chat"'
    mocks.getChatModels.mockImplementation(() => new Promise(() => undefined))
    mocks.resolveApiProviderForModel.mockResolvedValue('custom-openai-api')
    mocks.bgStream.mockImplementation(() =>
      (async function* () {
        yield streamChunk('Generated analysis')
        yield 'data: [DONE]'
      })()
    )
    mocks.bgRequest.mockResolvedValue({ processing: { analysis: 'Generated analysis' } })

    render(
      <AnalysisModal
        open
        onClose={vi.fn()}
        mediaId={42}
        onAnalysisGenerated={vi.fn()}
      />
    )

    expect(screen.getByLabelText('Model')).toHaveAttribute(
      'data-selected-value',
      'tldw:custom-openai-api:local-uat-chat'
    )
    fireEvent.click(
      screen.getByRole('button', { name: 'Generate Analysis' })
    )

    await waitFor(() => {
      expect(mocks.resolveApiProviderForModel).toHaveBeenCalledWith({
        modelId: 'tldw:custom-openai-api:local-uat-chat'
      })
      expect(mocks.bgStream).toHaveBeenCalledWith(
        expect.objectContaining({
          body: expect.objectContaining({
            model: 'custom-openai-api:local-uat-chat',
            api_provider: 'custom-openai-api'
          })
        })
      )
    })
  })

  it('waits for the catalog when no persisted model is selected', () => {
    mocks.getChatModels.mockImplementation(() => new Promise(() => undefined))

    render(
      <AnalysisModal
        open
        onClose={vi.fn()}
        mediaId={42}
        onAnalysisGenerated={vi.fn()}
      />
    )

    expect(
      screen.getByRole('button', { name: 'Generate Analysis' })
    ).toBeDisabled()
  })

  it('falls back to the live catalog when a persisted model is no longer available', async () => {
    state.selectedModel = 'tldw:removed-model'
    mocks.getChatModels.mockResolvedValue([{ id: 'available-model', name: 'Available model' }])
    mocks.bgStream.mockImplementation(() =>
      (async function* () {
        yield streamChunk('Generated analysis')
        yield 'data: [DONE]'
      })()
    )
    mocks.bgRequest.mockResolvedValue({ analysis: 'Generated analysis' })

    render(
      <AnalysisModal
        open
        onClose={vi.fn()}
        mediaId={42}
        onAnalysisGenerated={vi.fn()}
      />
    )

    await waitFor(() => {
      expect(mocks.getChatModels).toHaveBeenCalled()
      expect(screen.getByRole('button', { name: 'Generate Analysis' })).not.toBeDisabled()
    })
    fireEvent.click(screen.getByRole('button', { name: 'Generate Analysis' }))

    await waitFor(() => {
      expect(mocks.resolveApiProviderForModel).toHaveBeenCalledWith({
        modelId: 'tldw:available-model'
      })
      expect(mocks.bgStream).toHaveBeenCalledWith(
        expect.objectContaining({
          body: expect.objectContaining({ model: 'available-model' })
        })
      )
    })
  })

  it('generates and saves an analysis using only the stored media ID', async () => {
    mocks.bgStream.mockImplementation(async function* () { yield streamChunk('Book analysis') })
    mocks.bgRequest.mockResolvedValue({ analysis: 'Book analysis' })
    const onGenerated = vi.fn()
    render(<AnalysisModal open onClose={vi.fn()} mediaId={42} onAnalysisGenerated={onGenerated} />)
    const button = screen.getByRole('button', { name: 'Generate Analysis' })
    await waitFor(() => expect(button).not.toBeDisabled())
    fireEvent.click(button)
    await waitFor(() => expect(onGenerated).toHaveBeenCalled())
    expect(mocks.bgStream.mock.calls[0][0].path).toBe('/api/v1/chat/completions/media/42')
    expect(JSON.stringify(mocks.bgStream.mock.calls[0][0].body).length).toBeLessThan(4096)
    expect(mocks.bgRequest.mock.calls[0][0].body).not.toHaveProperty('content')
    expect(mocks.bgRequest.mock.calls[0][0].body.source_sha256).toBe('a'.repeat(64))
  })

  it('reports a size rejection without retrying generation or saving', async () => {
    mocks.bgStream.mockImplementation(() => { throw Object.assign(new Error('Payload too large'), { status: 413 }) })
    render(<AnalysisModal open onClose={vi.fn()} mediaId={42} />)
    const button = screen.getByRole('button', { name: 'Generate Analysis' })
    await waitFor(() => expect(button).not.toBeDisabled())
    fireEvent.click(button)
    await waitFor(() => expect(mocks.messageError).toHaveBeenCalledWith(
      'This item is too large to analyze in one request. Choose a model with a larger context window or split the item into smaller parts.'
    ))
    expect(mocks.bgRequest).not.toHaveBeenCalled()
  })

  it('asks to rerun if the item changed before saving', async () => {
    mocks.bgStream.mockImplementation(async function* () { yield streamChunk('Old analysis') })
    mocks.bgRequest.mockRejectedValue({
      status: 409,
      details: { detail: { code: 'media_analysis_source_changed' } }
    })
    const onGenerated = vi.fn()
    render(<AnalysisModal open onClose={vi.fn()} mediaId={42} onAnalysisGenerated={onGenerated} />)
    const button = screen.getByRole('button', { name: 'Generate Analysis' })
    await waitFor(() => expect(button).not.toBeDisabled())
    fireEvent.click(button)
    await waitFor(() => expect(mocks.messageError).toHaveBeenCalledWith(
      'This item changed during analysis. Run the analysis again.'
    ))
    expect(onGenerated).not.toHaveBeenCalled()
  })

  it('preserves preset/custom prompt behavior and sends expected request body', async () => {
    mocks.bgStream.mockImplementation(() =>
      (async function* () {
        yield streamChunk('Generated ')
        yield streamChunk('analysis output')
        yield 'data: [DONE]'
      })()
    )

    mocks.bgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      if (request.path === '/api/v1/media/42/versions' && request.method === 'POST') {
        return { analysis: 'Generated analysis output' }
      }
      return {}
    })

    const onAnalysisGenerated = vi.fn()
    const onClose = vi.fn()

    render(
      <AnalysisModal
        open
        onClose={onClose}
        mediaId={42}
        onAnalysisGenerated={onAnalysisGenerated}
      />
    )

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Generate Analysis' })).not.toBeDisabled()
    })

    fireEvent.click(screen.getByRole('button', { name: 'Advanced' }))
    fireEvent.click(screen.getByRole('button', { name: 'Show Presets' }))
    fireEvent.click(screen.getByRole('button', { name: 'Critical Review' }))

    const systemPrompt = screen.getByLabelText('System Prompt') as HTMLTextAreaElement
    expect(systemPrompt.value).toContain('Act as a critical reviewer.')

    const userPrefix = screen.getByLabelText('User Prompt Prefix') as HTMLTextAreaElement
    fireEvent.change(userPrefix, { target: { value: 'CUSTOM PREFIX' } })

    fireEvent.click(screen.getByRole('button', { name: 'Generate Analysis' }))

    await waitFor(() => {
      expect(onAnalysisGenerated).toHaveBeenCalledWith(
        'Generated analysis output',
        expect.stringContaining('Act as a critical reviewer.')
      )
    })

    expect(mocks.bgStream).toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/v1/chat/completions/media/42',
        method: 'POST',
        body: expect.objectContaining({
          stream: true,
          messages: [
            expect.objectContaining({
              role: 'system',
              content: expect.stringContaining('Act as a critical reviewer.')
            }),
            expect.objectContaining({
              role: 'user',
              content: 'CUSTOM PREFIX'
            })
          ]
        })
      })
    )

    await waitFor(() => {
      expect(mocks.bgRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          path: '/api/v1/media/42/versions',
          method: 'POST',
          body: expect.objectContaining({
            analysis_content: 'Generated analysis output',
            prompt: expect.stringContaining('Act as a critical reviewer.')
          })
        })
      )
    })

    expect(mocks.messageSuccess).toHaveBeenCalledWith('Analysis generated and saved')
    expect(screen.getByDisplayValue('Generated analysis output')).toBeVisible()
    expect(onClose).not.toHaveBeenCalled()
  })

  it('notifies consumers only after the generated analysis is persisted', async () => {
    let resolveVersionSave: (() => void) | null = null
    const versionSavePending = new Promise<void>((resolve) => {
      resolveVersionSave = resolve
    })
    mocks.bgStream.mockImplementation(() =>
      (async function* () {
        yield streamChunk('Persisted analysis')
        yield 'data: [DONE]'
      })()
    )
    mocks.bgRequest.mockImplementation(
      async (request: { path?: string; method?: string }) => {
        if (request.path === '/api/v1/media/42/versions' && request.method === 'POST') {
          await versionSavePending
          return { analysis: 'Persisted analysis' }
        }
        return {}
      }
    )

    const onAnalysisGenerated = vi.fn()
    render(
      <AnalysisModal
        open
        onClose={vi.fn()}
        mediaId={42}
        onAnalysisGenerated={onAnalysisGenerated}
      />
    )

    const generateButton = await screen.findByRole('button', {
      name: 'Generate Analysis'
    })
    await waitFor(() => expect(generateButton).not.toBeDisabled())
    fireEvent.click(generateButton)

    await waitFor(() => {
      expect(mocks.bgRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          path: '/api/v1/media/42/versions',
          method: 'POST'
        })
      )
    })
    expect(onAnalysisGenerated).not.toHaveBeenCalled()

    resolveVersionSave?.()
    await waitFor(() => {
      expect(onAnalysisGenerated).toHaveBeenCalledWith(
        'Persisted analysis',
        expect.any(String)
      )
    })
    expect(mocks.bgRequest).not.toHaveBeenCalledWith(
      expect.objectContaining({ method: 'PUT' })
    )
  })

  it('does not accept a stale prior analysis as persistence evidence', async () => {
    mocks.bgStream.mockImplementation(() =>
      (async function* () {
        yield streamChunk('Fresh analysis')
        yield 'data: [DONE]'
      })()
    )
    mocks.bgRequest.mockImplementation(
      async (request: { path?: string; method?: string }) => {
        if (request.path === '/api/v1/media/42/versions' && request.method === 'POST') {
          return { analysis: 'Prior analysis' }
        }
        if (request.path === '/api/v1/media/42' && request.method === 'GET') {
          return { analysis: 'Prior analysis' }
        }
        return {}
      }
    )

    const onAnalysisGenerated = vi.fn()
    render(
      <AnalysisModal
        open
        onClose={vi.fn()}
        mediaId={42}
        onAnalysisGenerated={onAnalysisGenerated}
      />
    )

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Generate Analysis' })).not.toBeDisabled()
    })
    fireEvent.click(screen.getByRole('button', { name: 'Generate Analysis' }))

    await waitFor(() => {
      expect(mocks.messageError).toHaveBeenCalledWith('Failed to save analysis to media item')
    })
    expect(onAnalysisGenerated).not.toHaveBeenCalled()
  })

  it('accepts a generated analysis returned only through media versions', async () => {
    mocks.bgStream.mockImplementation(() =>
      (async function* () {
        yield streamChunk('Versioned analysis')
        yield 'data: [DONE]'
      })()
    )
    mocks.bgRequest.mockImplementation(
      async (request: { path?: string; method?: string }) => {
        if (request.path === '/api/v1/media/42/versions' && request.method === 'POST') {
          return {}
        }
        if (request.path === '/api/v1/media/42' && request.method === 'GET') {
          return {
            versions: [
              {
                version_number: 2,
                analysis_content: 'Versioned analysis'
              }
            ]
          }
        }
        return {}
      }
    )

    const onAnalysisGenerated = vi.fn()
    render(
      <AnalysisModal
        open
        onClose={vi.fn()}
        mediaId={42}
        onAnalysisGenerated={onAnalysisGenerated}
      />
    )

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Generate Analysis' })).not.toBeDisabled()
    })
    fireEvent.click(screen.getByRole('button', { name: 'Generate Analysis' }))

    await waitFor(() => {
      expect(onAnalysisGenerated).toHaveBeenCalledWith(
        'Versioned analysis',
        expect.any(String)
      )
    })
    expect(mocks.messageError).not.toHaveBeenCalledWith(
      'Failed to save analysis to media item'
    )
  })

  it('does not fetch media content to open the analysis modal', async () => {
    render(<AnalysisModal open onClose={vi.fn()} mediaId={42} />)
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Generate Analysis' })).not.toBeDisabled()
    )
    expect(mocks.bgRequest).not.toHaveBeenCalled()
  })

  it.each([
    ["provider unavailable", "Failed to generate analysis"],
    ["request timed out", "timed out"],
  ])('contains %s locally and leaves analysis retry available', async (failureText, feedback) => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const consoleWarn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const failure = new Error(failureText + ' private-upstream-sentinel')
    mocks.bgStream.mockImplementation(() => { throw failure })
    mocks.bgRequest.mockRejectedValue(failure)
    const onClose = vi.fn(), onGenerated = vi.fn()
    try {
      render(<AnalysisModal open onClose={onClose} mediaId={42} onAnalysisGenerated={onGenerated} />)
      const button = screen.getByRole('button', { name: 'Generate Analysis' })
      await waitFor(() => expect(button).not.toBeDisabled())
      fireEvent.click(button)
      await waitFor(() => expect(mocks.messageError).toHaveBeenCalled())
      expect(mocks.messageError.mock.calls[0][0]).toMatch(new RegExp(feedback, 'i'))
      expect(button).not.toBeDisabled()
      expect((await Promise.allSettled(mocks.handledPromises)).map((outcome) => outcome.status)).toEqual(['fulfilled'])
      expect(onGenerated).not.toHaveBeenCalled()
      expect(onClose).not.toHaveBeenCalled()
      expect(mocks.bgRequest.mock.calls.every(([init]) => !init.path.includes('/versions'))).toBe(true)
      expect(consoleError).not.toHaveBeenCalled()
      expect(JSON.stringify(consoleWarn.mock.calls)).not.toContain('private-upstream-sentinel')
      mocks.bgStream.mockImplementation(async function* () { yield streamChunk('Recovered analysis') })
      mocks.bgRequest.mockResolvedValue({ processing: { analysis: 'Recovered analysis' } })
      fireEvent.click(button)
      await waitFor(() => expect(onGenerated).toHaveBeenCalledWith('Recovered analysis', expect.any(String)))
    } finally { consoleError.mockRestore(); consoleWarn.mockRestore() }
  })

  it('shows provider recovery copy when generation fails without a provider', async () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    mocks.bgStream.mockImplementation(() =>
      (async function* () {
        yield Promise.reject(new Error('Error: Analysis API provider is required.'))
      })()
    )
    mocks.bgRequest.mockRejectedValueOnce(new Error('Error: Analysis API provider is required.'))

    render(
      <AnalysisModal
        open
        onClose={vi.fn()}
        mediaId={42}
        onAnalysisGenerated={vi.fn()}
      />
    )

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Generate Analysis' })).not.toBeDisabled()
    })

    fireEvent.click(screen.getByRole('button', { name: 'Generate Analysis' }))

    await waitFor(() => {
      expect(mocks.messageError).toHaveBeenCalledWith(
        'Choose an analysis provider, then retry analysis.'
      )
    })
    consoleError.mockRestore()
  })
  it('does not reveal a late saved version after generation was cancelled', async () => {
    let finish!: (value: unknown) => void
    mocks.bgStream.mockImplementation(async function* () {
      yield streamChunk('Late saved analysis')
    })
    mocks.bgRequest.mockImplementation(
      () =>
        new Promise((resolve) => {
          finish = resolve
        }),
    )
    const generated = vi.fn()
    render(
      <AnalysisModal
        open
        onClose={vi.fn()}
        mediaId={42}
        onAnalysisGenerated={generated}
      />,
    )
    await waitFor(() =>
      expect(
        screen.getByRole('button', { name: 'Generate Analysis' }),
      ).toBeEnabled(),
    )
    fireEvent.click(screen.getByRole('button', { name: 'Generate Analysis' }))
    await waitFor(() => expect(mocks.bgRequest).toHaveBeenCalled())
    fireEvent.click(screen.getByRole('button', { name: 'Cancel generation' }))
    finish({
      processing: { analysis: 'Late saved analysis' },
      versions: [
        { version_number: 4, analysis_content: 'Late saved analysis' },
      ],
    })
    await waitFor(() =>
      expect(
        screen.getByRole('button', { name: 'Generate Analysis' }),
      ).toBeEnabled(),
    )
    await Promise.all(mocks.handledPromises)
    expect(generated).not.toHaveBeenCalled()
    expect(
      screen.queryByText('Saved analysis · version 4'),
    ).not.toBeInTheDocument()
  })
  it('B09 never persists an interrupted partial stream when fallback also fails', async () => {
    mocks.bgStream.mockImplementation(async function* () { yield streamChunk('Incomplete prefix'); throw new Error('Stream interrupted') });
    mocks.bgRequest.mockRejectedValue(new Error('Fallback unavailable'));
    const onGenerated = vi.fn();
    render(<AnalysisModal open onClose={vi.fn()} mediaId={42} onAnalysisGenerated={onGenerated} />);
    const button = screen.getByRole('button', { name: 'Generate Analysis' });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);
    await waitFor(() => expect(mocks.messageError).toHaveBeenCalled());
    expect(mocks.bgRequest.mock.calls.filter(([request]) => request.method === 'POST' && request.path.endsWith('/versions'))).toEqual([]);
    expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/v1/chat/completions/media/42', body: expect.objectContaining({ stream: false }), abortSignal: expect.any(AbortSignal) }));
    expect(onGenerated).not.toHaveBeenCalled();
  });

  it.each([
    { event: 'stream_transport_interrupted' },
    { error: { code: 'provider_error', message: 'The stream failed' } },
  ])('discards partial analysis after a terminal frame %j', async (event) => {
    mocks.bgStream.mockImplementation(async function* () {
      yield streamChunk('Incomplete prefix')
      yield JSON.stringify(event)
    })
    mocks.bgRequest.mockRejectedValue(new Error('Fallback unavailable'))
    const onGenerated = vi.fn()
    render(<AnalysisModal open onClose={vi.fn()} mediaId={42} onAnalysisGenerated={onGenerated} />)
    const button = screen.getByRole('button', { name: 'Generate Analysis' })
    await waitFor(() => expect(button).toBeEnabled())
    fireEvent.click(button)

    await waitFor(() => expect(mocks.messageError).toHaveBeenCalled())
    expect(mocks.bgStream).toHaveBeenCalledWith(expect.objectContaining({ expectDoneSentinel: true }))
    expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: '/api/v1/chat/completions/media/42',
      body: expect.objectContaining({ stream: false }),
    }))
    expect(mocks.bgRequest.mock.calls.some(([request]) => request.path.endsWith('/versions'))).toBe(false)
    expect(onGenerated).not.toHaveBeenCalled()
  })

  it('B09 cancellation aborts a fallback request before it can save a version', async () => {
    mocks.bgStream.mockImplementation(() => ({ [Symbol.asyncIterator]: () => ({ next: async () => { throw new Error('Stream unavailable') } }) }));
    let request: { abortSignal?: AbortSignal } | undefined;
    let release!: (value: unknown) => void;
    mocks.bgRequest.mockImplementation((init: { path: string; abortSignal?: AbortSignal }) => {
      request = init;
      return new Promise(resolve => { release = resolve });
    });
    const onGenerated = vi.fn();
    render(<AnalysisModal open onClose={vi.fn()} mediaId={42} onAnalysisGenerated={onGenerated} />);
    const button = screen.getByRole('button', { name: 'Generate Analysis' });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);
    await waitFor(() => expect(request).toBeDefined());
    fireEvent.click(screen.getByRole('button', { name: 'Cancel generation' }));
    release({ choices: [{ message: { content: 'Late fallback' } }] });
    await waitFor(() => expect(button).toBeEnabled());
    expect(request?.abortSignal?.aborted).toBe(true);
    expect(onGenerated).not.toHaveBeenCalled();
    expect(mocks.bgRequest.mock.calls.some(([init]) => init.path.endsWith('/versions'))).toBe(false);
  });

})
