/* One native-surface diagnostic. No server, provider, storage seed or tab fallback. */
const { createRequire } = require('node:module')
const { readFileSync, writeFileSync } = require('node:fs')
const path = require('node:path')
const { pathToFileURL } = require('node:url')
const { isDeepStrictEqual } = require('node:util')

const source = process.env.UAT_SOURCE_ROOT
const frontendRequire = createRequire(path.join(source, 'apps/tldw-frontend/package.json'))
const { test, expect, chromium } = frontendRequire('@playwright/test')
const title = 'opens an actual docked sidepanel through the existing Settings button'

function prepareManifestComparison(manifest, observedManifest) {
  // Chromium localizes loaded manifests and adds current_locale in RAM.
  // Only that browser-owned field is adapted; disk/resource bytes stay exact.
  const isLocale = value => typeof value === 'string' && value.length <= 32 &&
    /^[A-Za-z]{2,3}(?:[_-][A-Za-z0-9]{2,8}){0,3}$/.test(value)
  const artifactLocalized = isLocale(manifest.default_locale)
  const artifactDeclaresLocale = Object.hasOwn(manifest, 'current_locale')
  const runtimeLocalePresent = Object.hasOwn(observedManifest, 'current_locale')
  const runtimeLocaleValid = runtimeLocalePresent && isLocale(observedManifest.current_locale)
  if (artifactLocalized && !artifactDeclaresLocale && runtimeLocaleValid) {
    delete observedManifest.current_locale
  }
  return {
    artifactLocalized, artifactDeclaresLocale, runtimeLocalePresent, runtimeLocaleValid,
    remainderEqual: isDeepStrictEqual(observedManifest, manifest),
  }
}

function closedLaunchExceptionClass(error) {
  let name
  try { name = error?.name } catch { return 'unclassified' }
  return ['Error', 'TimeoutError', 'TypeError', 'SyntaxError'].includes(name) ? name : 'unclassified'
}

const NATIVE_CAPABILITY_TYPES = Object.freeze([
  'page', 'other', 'background_page', 'iframe', 'worker',
  'shared_worker', 'service_worker', 'webview', 'tab',
])

function ownedNativeTargetCounts(response, extensionId) {
  if (!response || Array.isArray(response) || Object.keys(response).length !== 1 ||
      !Array.isArray(response.targetInfos) || response.targetInfos.length > 128) return null
  const counts = Object.fromEntries(NATIVE_CAPABILITY_TYPES.map(type => [type, 0]))
  let owned = 0
  for (const row of response.targetInfos) {
    if (!row || Array.isArray(row) || typeof row.url !== 'string' || row.url.length > 4096) return null
    if (!row.url.startsWith('chrome-extension://')) continue
    let url
    try { url = new URL(row.url) } catch { return null }
    if (url.host !== extensionId || url.pathname !== '/sidepanel.html' || url.username || url.password) continue
    if (!NATIVE_CAPABILITY_TYPES.includes(row.type) || ++owned > 8) return null
    counts[row.type] += 1
  }
  return counts
}

function ownedNativeTargetFacts(response, extensionId) {
  const facts = {
    optionsTargets: 0, optionsReference: 'missing',
    contextValid: 0, contextMissing: 0, contextInvalid: 0,
    attachedTrue: 0, attachedFalse: 0, attachedUnknown: 0,
    subtypePresent: 0, subtypeAbsent: 0, subtypeInvalid: 0,
    sameContext: 0, differentContext: 0, unknownContext: 0,
  }
  const validContext = value => typeof value === 'string' && value.length > 0 && value.length <= 512 && !/[\u0000-\u001f\u007f]/.test(value)
  try {
    const panels = [], options = []
    for (const row of response.targetInfos) {
      if (!row.url.startsWith('chrome-extension://')) continue
      const url = new URL(row.url)
      if (url.host !== extensionId || url.username || url.password) continue
      if (url.pathname === '/sidepanel.html') panels.push(row)
      if (url.pathname === '/options.html') options.push(row)
    }
    if (panels.length > 8 || options.length > 8) return null
    facts.optionsTargets = options.length
    facts.optionsReference = options.length === 0 ? 'missing' : options.length > 1 ? 'ambiguous' :
      options[0].type === 'page' && validContext(options[0].browserContextId) ? 'unique' : 'invalid'
    for (const row of panels) {
      const contextValid = validContext(row.browserContextId)
      if (contextValid) facts.contextValid += 1
      else if (!Object.hasOwn(row, 'browserContextId')) facts.contextMissing += 1
      else facts.contextInvalid += 1
      if (row.attached === true) facts.attachedTrue += 1
      else if (row.attached === false) facts.attachedFalse += 1
      else facts.attachedUnknown += 1
      if (!Object.hasOwn(row, 'subtype')) facts.subtypeAbsent += 1
      else if (typeof row.subtype === 'string' && row.subtype.length > 0 && row.subtype.length <= 128 && !/[\u0000-\u001f\u007f]/.test(row.subtype)) facts.subtypePresent += 1
      else facts.subtypeInvalid += 1
      if (!contextValid || facts.optionsReference !== 'unique') facts.unknownContext += 1
      else if (row.browserContextId === options[0].browserContextId) facts.sameContext += 1
      else facts.differentContext += 1
    }
    return facts
  } catch { return null }
}

function observePublicPages(context, extensionId) {
  const records = new Map()
  let valid = typeof extensionId === 'string' && /^[a-p]{32}$/.test(extensionId)
  let pageEvents = 0, closedPages = 0, sidepanelSeenPages = 0
  let stopped = false, registered = false, finished
  const classify = value => {
    if (typeof value !== 'string' || value.length > 4096) { valid = false; return 'other' }
    if (value === '') return 'empty'
    try {
      const url = new URL(value)
      if (url.protocol === 'about:' && url.pathname === 'blank') return 'empty'
      if (url.protocol === 'chrome-extension:' && url.host === extensionId && !url.username && !url.password) {
        if (url.pathname === '/sidepanel.html') return 'sidepanel'
        if (url.pathname === '/options.html') return 'options'
      }
      return 'other'
    } catch { valid = false; return 'other' }
  }
  const observe = (page, event) => {
    if (stopped) return
    if (event && ++pageEvents > 16) valid = false
    if (records.has(page)) return
    if (!page || records.size >= 16) { valid = false; return }
    const record = { closed: false, seen: false, closeRegistered: false, navigationRegistered: false }
    records.set(page, record)
    const noteURL = () => {
      try {
        if (classify(page.url()) === 'sidepanel' && !record.seen) {
          record.seen = true
          sidepanelSeenPages += 1
        }
      } catch { valid = false }
    }
    record.close = () => {
      if (stopped) return
      if (!record.closed) { record.closed = true; closedPages += 1 }
      noteURL()
    }
    record.navigate = frame => {
      if (stopped) return
      try { if (frame === page.mainFrame()) noteURL() } catch { valid = false }
    }
    try {
      record.closeRegistered = true
      page.on('close', record.close)
      record.navigationRegistered = true
      page.on('framenavigated', record.navigate)
      noteURL()
    } catch { valid = false }
  }
  const onPage = page => observe(page, true)
  try {
    if (!valid) throw new Error('Invalid observation identity')
    registered = true
    context.on('page', onPage)
    const initial = context.pages()
    if (!Array.isArray(initial) || initial.length > 16 || new Set(initial).size !== initial.length) valid = false
    else initial.forEach(page => observe(page, false))
  } catch { valid = false }
  return { finish() {
    if (finished) return finished
    const counts = { total: 0, sidepanel: 0, options: 0, empty: 0, other: 0 }
    try {
      const current = context.pages()
      if (!Array.isArray(current) || current.length > 16 || new Set(current).size !== current.length) valid = false
      else {
        counts.total = current.length
        for (const page of current) {
          observe(page, false)
          const category = classify(page.url())
          counts[category] += 1
          const record = records.get(page)
          if (category === 'sidepanel' && record && !record.seen) { record.seen = true; sidepanelSeenPages += 1 }
        }
      }
    } catch { valid = false }
    stopped = true
    let listenerCleanup = true
    if (registered) {
      try { context.off('page', onPage) } catch { listenerCleanup = false }
    }
    for (const [page, record] of records) {
      if (record.closeRegistered) {
        try { page.off('close', record.close) } catch { listenerCleanup = false }
      }
      if (record.navigationRegistered) {
        try { page.off('framenavigated', record.navigate) } catch { listenerCleanup = false }
      }
    }
    valid = valid && listenerCleanup && pageEvents <= 16 && closedPages <= 16 && sidepanelSeenPages <= 16
    const observed = { ...counts, pageEvents, closedPages, sidepanelSeenPages }
    finished = { status: valid ? 'observed' : 'invalid',
      ...Object.fromEntries(Object.entries(observed).map(([key, value]) => [key, valid ? value : null])), listenerCleanup }
    return finished
  } }
}

async function readForegroundOptionsWindow() {
  let queryEntered = false
  const reply = (status, windowId = null) => ({ status, windowId, queryEntered })
  try {
    if (typeof globalThis.chrome?.windows?.getCurrent !== 'function') return reply('unsupported')
    queryEntered = true
    const window = await chrome.windows.getCurrent()
    const id = window?.id
    return Number.isInteger(id) && id >= 0 && id <= 2147483647 ? reply('valid', id) : reply('invalid')
  } catch { return reply('failed') }
}

function closedForegroundWindow(value) {
  if (!value || Array.isArray(value) || Object.keys(value).sort().join(',') !== 'queryEntered,status,windowId' ||
      !['valid', 'invalid', 'unsupported', 'failed'].includes(value.status) || typeof value.queryEntered !== 'boolean') return false
  if (value.status === 'valid') return value.queryEntered && Number.isInteger(value.windowId) && value.windowId >= 0 && value.windowId <= 2147483647
  return value.windowId === null && value.queryEntered === (value.status !== 'unsupported')
}

function readOwnedExtensionViews({ extensionId, windowId }) {
  let queryEntered = false
  const empty = status => ({ status, windowCount: null, visibility: 'unobserved', focused: null, queryEntered })
  try {
    if (typeof globalThis.chrome?.extension?.getViews !== 'function') return empty('unsupported')
    queryEntered = true
    const views = chrome.extension.getViews({ windowId })
    if (!Array.isArray(views) || views.length > 128) return empty('invalid')
    const owned = []
    for (const view of views) {
      const href = view?.location?.href
      if (typeof href !== 'string' || href.length > 4096) return empty('invalid')
      if (!href.startsWith('chrome-extension://')) continue
      let url
      try { url = new URL(href) } catch { return empty('invalid') }
      if (url.host === extensionId && url.pathname === '/sidepanel.html' && !url.username && !url.password) owned.push(view)
      if (owned.length > 8) return empty('invalid')
    }
    if (owned.length !== 1) return { status: 'observed', windowCount: owned.length, visibility: 'unobserved', focused: null, queryEntered }
    const document = owned[0].document
    if (!['visible', 'hidden'].includes(document?.visibilityState) || typeof document.hasFocus !== 'function') return empty('invalid')
    const focused = document.hasFocus()
    if (typeof focused !== 'boolean') return empty('invalid')
    return { status: 'observed', windowCount: 1, visibility: document.visibilityState, focused, queryEntered }
  } catch { return empty('failed') }
}

function closedNativeViewFacts(value) {
  if (!value || Array.isArray(value) || Object.keys(value).sort().join(',') !== 'focused,queryEntered,status,visibility,windowCount' ||
      !['observed', 'unsupported', 'invalid', 'failed', 'timed-out'].includes(value.status) || typeof value.queryEntered !== 'boolean') return false
  if (value.status !== 'observed') return value.windowCount === null && value.visibility === 'unobserved' && value.focused === null
  if (!value.queryEntered || !Number.isInteger(value.windowCount) || value.windowCount < 0 || value.windowCount > 8) return false
  return value.windowCount === 1 ? ['visible', 'hidden'].includes(value.visibility) && typeof value.focused === 'boolean' :
    value.visibility === 'unobserved' && value.focused === null
}

async function observeNativeCapabilities(context, options, extensionId, windowId, deadline) {
  const inputs = {
    extensionIdValid: typeof extensionId === 'string' && /^[a-p]{32}$/.test(extensionId),
    nativeWindowIdValid: Number.isInteger(windowId) && windowId >= 0 && windowId <= 2147483647,
  }
  const emptyCdp = (status, queryEntered = false, rejection = 'none') => ({ status, targetCounts: null, targetFacts: null, sessionDetached: null, queryEntered, rejection })
  const emptyViews = (status, details = {}) => ({
    status, windowCount: null, visibility: 'unobserved', focused: null,
    foregroundWindow: 'unobserved', windowQueryEntered: false, queryEntered: false,
    windowIdsEqual: null, rejection: 'none', ...details,
  })
  const result = { inputs, cdp: emptyCdp('timed-out'), views: emptyViews('timed-out') }
  if (!inputs.extensionIdValid) {
    return { inputs, cdp: emptyCdp('invalid', false, 'invalid-extension-id'), views: emptyViews('invalid', { rejection: 'invalid-extension-id' }) }
  }
  const remaining = Math.min(1000, deadline - performance.now())
  if (!Number.isFinite(remaining) || remaining <= 0) return result
  let expired = false, session, retirement, timer
  const detach = () => {
    if (!session) return Promise.resolve(null)
    if (!retirement) {
      try {
        retirement = typeof session.detach === 'function' ? Promise.resolve(session.detach()).then(() => true, () => false) : Promise.resolve(false)
      } catch { retirement = Promise.resolve(false) }
    }
    return retirement
  }
  const cdp = async () => {
    let observed = emptyCdp('failed')
    try {
      const browser = typeof context?.browser === 'function' ? context.browser() : null
      if (!browser || typeof browser.newBrowserCDPSession !== 'function') return emptyCdp('unsupported')
      session = await browser.newBrowserCDPSession()
      if (expired) return emptyCdp('timed-out')
      if (!session || typeof session.send !== 'function' || typeof session.detach !== 'function') observed = emptyCdp('invalid')
      else {
        result.cdp.queryEntered = true
        const response = await session.send('Target.getTargets')
        if (expired) return emptyCdp('timed-out')
        const counts = ownedNativeTargetCounts(response, extensionId)
        const facts = counts ? ownedNativeTargetFacts(response, extensionId) : null
        observed = counts && facts ? { ...emptyCdp('observed', true), targetCounts: counts, targetFacts: facts } : emptyCdp('invalid', true)
      }
    } catch { observed = emptyCdp('failed', result.cdp.queryEntered) }
    finally {
      if (session) {
        const detached = await detach()
        observed.sessionDetached = detached
        if (!detached) observed = { ...emptyCdp('failed', observed.queryEntered), sessionDetached: false }
      }
    }
    return observed
  }
  const views = async () => {
    let details = { windowQueryEntered: null, queryEntered: null, rejection: 'unobserved' }
    try {
      if (typeof options?.evaluate !== 'function') return emptyViews('unsupported', { foregroundWindow: 'unsupported', rejection: 'foreground-window-unavailable' })
      Object.assign(result.views, details)
      const foreground = await options.evaluate(readForegroundOptionsWindow)
      if (expired) return emptyViews('timed-out', details)
      if (!closedForegroundWindow(foreground)) return emptyViews('invalid', { foregroundWindow: 'invalid', windowQueryEntered: null, rejection: 'invalid-foreground-window' })
      details = {
        foregroundWindow: foreground.status, windowQueryEntered: foreground.queryEntered, queryEntered: false,
        windowIdsEqual: foreground.status === 'valid' && inputs.nativeWindowIdValid ? foreground.windowId === windowId : null,
        rejection: foreground.status === 'invalid' ? 'invalid-foreground-window' : foreground.status === 'unsupported' ? 'foreground-window-unavailable' : 'none',
      }
      if (foreground.status !== 'valid') return emptyViews(foreground.status, details)
      details.queryEntered = null
      details.rejection = 'unobserved'
      Object.assign(result.views, details)
      const observed = await options.evaluate(readOwnedExtensionViews, { extensionId, windowId: foreground.windowId })
      if (expired) return emptyViews('timed-out', details)
      return closedNativeViewFacts(observed) ? { ...emptyViews(observed.status, details), ...observed, rejection: 'none' } : emptyViews('invalid', details)
    } catch { return emptyViews('failed', details) }
  }
  const timeout = new Promise(resolve => {
    timer = setTimeout(() => { expired = true; void detach(); resolve() }, remaining)
  })
  const work = Promise.all([
    cdp().then(value => { if (!expired) result.cdp = value }),
    views().then(value => { if (!expired) result.views = value }),
  ])
  try {
    await Promise.race([work, timeout])
  } finally { clearTimeout(timer) }
  return result
}

async function recordNativePageFailure(error, receipt, context, options, extensionId, deadline) {
  try {
    const windowId = receipt.nativeContexts?.[0]?.windowId
    receipt.nativeCapabilityObservation = await observeNativeCapabilities(context, options, extensionId, windowId, deadline)
  } finally { throw error }
}

test(title, async () => {
  test.setTimeout(180_000)
  const nativeCapabilityDeadline = performance.now() + 180_000
  const { createArtifactSeal, verifyArtifactSeal } = await import(pathToFileURL(
    path.join(source, 'apps/tldw-frontend/scripts/live-tier-uat/artifact-integrity.mjs')).href)
  const extensionDir = path.join(source, 'apps/extension/.output/chrome-mv3')
  const before = createArtifactSeal(extensionDir)
  const entries = new Map(before.entries.map(row => [row.path, row]))
  for (const name of ['manifest.json', 'background.js', 'options.html', 'sidepanel.html']) {
    expect(entries.get(name)?.type).toBe('file')
  }
  for (const name of ['options.html', 'sidepanel.html']) {
    expect(readFileSync(path.join(extensionDir, name), 'utf8')).not.toMatch(/\/@vite\/client|http:\/\/localhost:/)
  }
  const receipt = {
    diagnosticOnly: true, nativeUatQualified: false, certifiesRelease: false,
    gesture: 'settings-switch-to-sidebar', artifactSha256: before.sha256,
    nativeContexts: [], sameUrlTabContexts: 0, nativePageCount: 0, resourceReadbacks: [],
    artifactVerifiedAfter: false, contextClosed: false, pageErrors: 0,
    phase: 'extension-launch',
    launchObservation: {
      checkpoint: 'not-started', outcome: 'pending', exceptionClass: 'none', contextReturned: false,
    },
  }
  let context, publicPageObserver
  try {
    receipt.launchObservation.checkpoint = 'persistent-context'
    context = await chromium.launchPersistentContext(process.env.UAT_NATIVE_PROFILE, {
      channel: 'chromium', headless: false, viewport: null,
      ignoreDefaultArgs: ['--disable-extensions'],
      args: [`--disable-extensions-except=${extensionDir}`, `--load-extension=${extensionDir}`],
    })
    receipt.launchObservation.contextReturned = true
    receipt.launchObservation.checkpoint = 'page-observers'
    const observedPages = new WeakSet()
    const observeErrors = page => {
      if (observedPages.has(page)) return
      observedPages.add(page)
      page.on('pageerror', () => { receipt.pageErrors += 1 })
    }
    context.pages().forEach(observeErrors)
    context.on('page', observeErrors)
    receipt.launchObservation.checkpoint = 'extension-worker'
    const worker = context.serviceWorkers().find(row => row.url().startsWith('chrome-extension://')) ||
      await context.waitForEvent('serviceworker', { timeout: 30_000 })
    receipt.launchObservation.checkpoint = 'extension-identity'
    const extensionId = new URL(worker.url()).host
    expect(extensionId).toMatch(/^[a-p]{32}$/)
    receipt.extensionId = extensionId
    publicPageObserver = observePublicPages(context, extensionId)
    const origin = `chrome-extension://${extensionId}`
    receipt.launchObservation.checkpoint = 'manifest-file'
    const manifest = JSON.parse(readFileSync(path.join(extensionDir, 'manifest.json'), 'utf8'))
    receipt.launchObservation.checkpoint = 'manifest-readback'
    const observedManifest = await worker.evaluate(() => chrome.runtime.getManifest())
    receipt.launchObservation.checkpoint = 'manifest-match'
    receipt.manifestObservation = prepareManifestComparison(manifest, observedManifest)
    expect(receipt.manifestObservation).toEqual({
      artifactLocalized: true, artifactDeclaresLocale: false,
      runtimeLocalePresent: true, runtimeLocaleValid: true, remainderEqual: true,
    })
    expect(observedManifest).toEqual(manifest)
    receipt.launchObservation.checkpoint = 'options-page'
    const options = await context.newPage()
    receipt.launchObservation.checkpoint = 'ready'
    receipt.launchObservation.outcome = 'passed'
    receipt.phase = 'settings-ui'
    await options.goto(`${origin}/options.html#/settings`, { waitUntil: 'domcontentloaded', timeout: 15_000 })
    const button = options.getByRole('button', { name: 'Switch to Sidebar', exact: true })
    await expect(button).toBeVisible({ timeout: 15_000 })
    await expect(button).toBeEnabled()
    receipt.phase = 'user-click'
    await button.click({ timeout: 15_000 })
    const isPanel = value => {
      const url = new URL(value)
      return url.protocol === 'chrome-extension:' && url.hostname === extensionId && url.pathname === '/sidepanel.html'
    }
    const contexts = () => worker.evaluate(async () =>
      (await chrome.runtime.getContexts({ contextTypes: ['SIDE_PANEL', 'TAB'] })).map(row => ({
        contextType: row.contextType, contextId: row.contextId,
        documentId: row.documentId, documentUrl: row.documentUrl, windowId: row.windowId,
      })))
    receipt.phase = 'native-context'
    await expect.poll(async () => (await contexts()).filter(row =>
      row.contextType === 'SIDE_PANEL' && row.documentUrl && isPanel(row.documentUrl)).length,
    { timeout: 15_000 }).toBe(1)
    const observed = await contexts()
    receipt.nativeContexts = observed.filter(row => row.contextType === 'SIDE_PANEL' && row.documentUrl && isPanel(row.documentUrl))
    receipt.sameUrlTabContexts = observed.filter(row => row.contextType === 'TAB' && row.documentUrl && isPanel(row.documentUrl)).length
    expect(receipt.sameUrlTabContexts).toBe(0)
    receipt.phase = 'native-page'
    // A real panel must be exposed by the supported Page API. Never substitute a tab.
    try {
      await expect.poll(() => {
        receipt.nativePageCount = context.pages().filter(page => isPanel(page.url())).length
        return receipt.nativePageCount
      },
        { timeout: 15_000 }).toBe(1)
    } catch (error) {
      await recordNativePageFailure(error, receipt, context, options, extensionId, nativeCapabilityDeadline)
    }
    const panel = context.pages().find(page => isPanel(page.url()))
    await expect(panel.locator('body')).toBeVisible({ timeout: 15_000 })
    await panel.locator('body').click({ position: { x: 4, y: 4 }, timeout: 15_000 })
    const pageIdentity = await panel.evaluate(async () => ({
      url: location.href, windowId: (await chrome.windows.getCurrent()).id,
      tabPresent: (await chrome.tabs.getCurrent()) !== undefined,
      focusedAfterClick: document.hasFocus(),
    }))
    const cdp = await context.newCDPSession(panel)
    try {
      const { targetInfo } = await cdp.send('Target.getTargetInfo')
      receipt.page = { ...pageIdentity, targetId: targetInfo.targetId, targetUrl: targetInfo.url }
    } finally {
      await cdp.detach()
    }
    expect(receipt.page.windowId).toBe(receipt.nativeContexts[0].windowId)
    expect(receipt.page.tabPresent).toBe(false)
    expect(receipt.page.focusedAfterClick).toBe(true)
    expect(isPanel(receipt.page.targetUrl)).toBe(true)
    receipt.phase = 'resource-readback'
    const resourcePaths = new Set(['manifest.json', 'background.js', 'options.html', 'sidepanel.html'])
    for (const page of [options, panel]) {
      for (const url of await page.evaluate(() => performance.getEntriesByType('resource').map(row => row.name))) {
        const parsed = new URL(url)
        if (parsed.protocol === 'chrome-extension:' && parsed.hostname === extensionId && parsed.pathname.endsWith('.js')) resourcePaths.add(parsed.pathname.slice(1))
      }
    }
    const readbacks = await worker.evaluate(async paths => Promise.all(paths.map(async file => {
      const response = await fetch(chrome.runtime.getURL(file))
      if (!response.ok) throw new Error('Owned extension resource readback failed')
      const digest = await crypto.subtle.digest('SHA-256', await response.arrayBuffer())
      return { path: file, sha256: Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('') }
    })), [...resourcePaths])
    for (const row of readbacks) expect(row.sha256).toBe(entries.get(row.path)?.sha256)
    receipt.resourceReadbacks = readbacks
    expect(receipt.pageErrors).toBe(0)
    receipt.phase = 'complete'
  } catch (error) {
    if (receipt.launchObservation.outcome !== 'passed') {
      receipt.launchObservation.outcome = 'failed'
      receipt.launchObservation.exceptionClass = closedLaunchExceptionClass(error)
    }
    throw error
  } finally {
    if (publicPageObserver) receipt.publicPageObservation = publicPageObserver.finish()
    try {
      if (context) await context.close()
      receipt.contextClosed = true
      verifyArtifactSeal(extensionDir, before)
      receipt.artifactVerifiedAfter = true
    } finally {
      writeFileSync(process.env.UAT_NATIVE_RECEIPT, `${JSON.stringify(receipt)}\n`, { encoding: 'utf8', mode: 0o600 })
    }
  }
})
