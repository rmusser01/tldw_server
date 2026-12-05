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

test(title, async () => {
  test.setTimeout(180_000)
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
  let context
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
    await expect.poll(() => {
      receipt.nativePageCount = context.pages().filter(page => isPanel(page.url())).length
      return receipt.nativePageCount
    },
      { timeout: 15_000 }).toBe(1)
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
