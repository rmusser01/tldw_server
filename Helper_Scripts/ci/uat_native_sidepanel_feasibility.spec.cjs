/* One native-surface diagnostic. No server, provider, storage seed or tab fallback. */
const { createRequire } = require('node:module')
const { readFileSync, writeFileSync, lstatSync, realpathSync, readdirSync, openSync, fstatSync, readSync, closeSync, constants: fsConstants } = require('node:fs')
const { createHash, randomBytes } = require('node:crypto')
const http = require('node:http')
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

const NATIVE_DRIVER_PROFILE = 'public-cdp-onconnect-instrumented'

function driverRequire(value) {
  if (!value) throw new Error('Instrumented native driver refused')
}

function driverIdentity(stat) {
  return { dev: stat.dev, ino: stat.ino, uid: stat.uid }
}

function driverSameIdentity(left, right) {
  return left.dev === right.dev && left.ino === right.ino && left.uid === right.uid
}

function bindNativeDriverLaunch(profile, browserType, caseDeadline) {
  driverRequire(process.platform === 'linux' && process.env.UAT_NATIVE_DRIVER_PROFILE === NATIVE_DRIVER_PROFILE)
  driverRequire(path.isAbsolute(profile) && path.dirname(profile) === process.env.HOME && path.basename(profile) === 'profile')
  const stat = lstatSync(profile)
  driverRequire(stat.isDirectory() && !stat.isSymbolicLink() && stat.uid === process.geteuid() &&
    (stat.mode & 0o077) === 0 && realpathSync(profile) === profile && readdirSync(profile).length === 0)
  const testRequire = createRequire(frontendRequire.resolve('@playwright/test/package.json'))
  const playwrightRequire = createRequire(testRequire.resolve('playwright/package.json'))
  const core = playwrightRequire.resolve('playwright-core/package.json')
  driverRequire(frontendRequire('@playwright/test/package.json').version === '1.65.1' &&
    JSON.parse(readFileSync(core, 'utf8')).version === '1.65.1')
  const bundle = JSON.parse(readFileSync(path.join(path.dirname(core), 'browsers.json'), 'utf8')).browsers
  const declared = bundle.filter(row => row.name === 'chromium')
  driverRequire(declared.length === 1 && declared[0].revision === '1255' && declared[0].browserVersion === '159.0.8154.6')
  const executable = browserType.executablePath()
  const executableRoot = realpathSync(process.env.PLAYWRIGHT_BROWSERS_PATH)
  driverRequire(path.isAbsolute(executable) && realpathSync(executable) === executable &&
    executable.startsWith(executableRoot + path.sep))
  const fingerprint = end => {
    const value = lstatSync(executable)
    driverRequire(value.isFile() && !value.isSymbolicLink() && value.size > 0 && value.size <= 512 * 1024 * 1024)
    let fd
    try {
      fd = openSync(executable, fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW)
      driverRequire(driverSameIdentity(fstatSync(fd), value))
      const hash = createHash('sha256'), buffer = Buffer.alloc(65536)
      let bytes = 0, count
      do {
        driverRequire(Number.isFinite(end) && performance.now() < end)
        count = readSync(fd, buffer, 0, Math.min(buffer.length, value.size - bytes + 1), null)
        bytes += count
        driverRequire(bytes <= value.size)
        hash.update(buffer.subarray(0, count))
      } while (count !== 0)
      driverRequire(bytes === value.size && fstatSync(fd).size === value.size &&
        driverSameIdentity(lstatSync(executable), value))
      return { ...driverIdentity(value), size: value.size, sha256: hash.digest('hex') }
    } finally { if (fd !== undefined) closeSync(fd) }
  }
  const expected = fingerprint(caseDeadline)
  return { profile, profileIdentity: driverIdentity(stat), check(browser, deadline) {
    const actual = fingerprint(Math.min(caseDeadline, deadline))
    return browser.version() === '159.0.8154.6' && driverSameIdentity(actual, expected) &&
      actual.size === expected.size && actual.sha256 === expected.sha256
  } }
}

function readNativeEndpoint(binding) {
  const current = lstatSync(binding.profile)
  driverRequire(current.isDirectory() && !current.isSymbolicLink() &&
    driverSameIdentity(driverIdentity(current), binding.profileIdentity))
  const filename = path.join(binding.profile, 'DevToolsActivePort')
  const before = lstatSync(filename)
  driverRequire(before.isFile() && !before.isSymbolicLink() && before.nlink === 1 &&
    before.uid === process.geteuid() && before.size > 0 && before.size <= 4096)
  let fd
  try {
    fd = openSync(filename, fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW)
    const opened = fstatSync(fd)
    driverRequire(driverSameIdentity(opened, before) && opened.size === before.size)
    const buffer = Buffer.alloc(4097)
    const count = readSync(fd, buffer, 0, buffer.length, null)
    driverRequire(count === before.size && count <= 4096)
    const text = buffer.subarray(0, count).toString('utf8')
    const after = fstatSync(fd)
    driverRequire(Buffer.byteLength(text) <= 4096 && driverSameIdentity(after, before) && after.size === before.size &&
      driverSameIdentity(lstatSync(filename), before))
    const rows = text.split('\n')
    if (rows.length === 3 && rows[2] === '') rows.pop()
    driverRequire(rows.length === 2 && /^[1-9][0-9]{0,4}$/.test(rows[0]) &&
      /^\/devtools\/browser\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(rows[1]))
    const port = Number(rows[0])
    driverRequire(port <= 65535)
    return { port, browserPath: rows[1], fileIdentity: driverIdentity(before), text }
  } finally { if (fd !== undefined) closeSync(fd) }
}

function nativeEndpointDescriptors(endpoint, register) {
  return new Promise((resolve, reject) => {
    let bytes = 0, chunks = [], response, settled = false
    const finish = (error, value) => {
      if (settled) return
      settled = true
      request.destroy()
      if (response) response.destroy()
      if (error) reject(new Error('Instrumented native endpoint refused'))
      else resolve(value)
    }
    const request = http.get({ hostname: '127.0.0.1', port: endpoint.port, path: '/json/list',
      agent: false, headers: { Host: '127.0.0.1:' + endpoint.port } }, incoming => {
      response = incoming
      if (incoming.statusCode !== 200 || incoming.headers.location) return finish(true)
      incoming.on('error', () => finish(true))
      incoming.on('data', chunk => {
        if (settled) return
        bytes += chunk.length
        if (bytes > 65536) finish(true)
        else chunks.push(chunk)
      })
      incoming.on('end', () => {
        try {
          const rows = JSON.parse(Buffer.concat(chunks).toString('utf8'))
          driverRequire(Array.isArray(rows) && rows.length <= 128)
          const fields = ['id', 'parentId', 'type', 'title', 'description', 'url', 'faviconUrl',
            'webSocketDebuggerUrl', 'devtoolsFrontendUrl']
          for (const row of rows) driverRequire(row && !Array.isArray(row) &&
            Object.keys(row).every(key => fields.includes(key)) &&
            typeof row.id === 'string' && /^[A-Za-z0-9-]{1,128}$/.test(row.id) &&
            typeof row.url === 'string' && row.url.length <= 4096 && typeof row.type === 'string')
          finish(false, rows)
        } catch { finish(true) }
      })
    })
    register(() => finish(true))
    request.on('error', () => finish(true))
  })
}

function createNativeDriver(context, options, extensionId, binding, caseDeadline) {
  const deadline = Math.min(caseDeadline, performance.now() + 1000)
  const proof = []
  let endpoint, originalOptions, nativeTarget, secondary, receiverRecord, initiatorRecord
  let proofClosing = false, secondaryClosing = false, requestAbort
  const observation = {
    profile: NATIVE_DRIVER_PROFILE, status: 'pending', checkpoint: 'owner', reason: 'none',
    workerContinuity: 'unknown', workerLifecycleEffects: 'unverified',
    runtimeBound: null, ownerEndpointMatched: null, targetContextMatched: null,
    senderDocumentMatched: null, documentStable: null, listenerRetired: null,
    receiverPortsRetired: null, initiatorRetired: null, proofHandlesRetired: null,
    proofRetired: null, secondaryRetired: null, withinAllowance: null,
    connectAttempts: 0, noDefaults: null, originalOwnerPageCount: null,
  }
  const remaining = end => {
    const value = end - performance.now()
    driverRequire(Number.isFinite(value) && value > 0)
    return value
  }
  const wait = async (work, end = deadline) => {
    let timer
    try {
      const timeout = new Promise((resolve, reject) => {
        timer = setTimeout(() => { if (requestAbort) requestAbort(); reject(new Error('Instrumented native deadline expired')) }, remaining(end))
      })
      return await Promise.race([work, timeout])
    } finally { if (timer !== undefined) clearTimeout(timer) }
  }
  const retire = record => {
    if (record.retirement) return record.retirement
    if (record.pending) return record.promise.then(() => retire(record), () => false)
    if (!record.value) return Promise.resolve(false)
    record.retirement = Promise.resolve().then(() => record.dispose(record.value)).then(
      value => { record.retired = value === true; return record.retired },
      () => { record.retired = false; return false })
    return record.retirement
  }
  const acquire = (factory, dispose, kind = 'session') => {
    const record = { pending: true, retired: null, kind, dispose }
    if (kind === 'secondary') secondary = record
    else proof.push(record)
    try {
      record.promise = Promise.resolve().then(() => {
        remaining(deadline)
        return factory()
      }).then(value => {
        record.pending = false; record.value = value
        if (kind === 'secondary' ? secondaryClosing : proofClosing) void retire(record)
        return value
      }, error => { record.pending = false; throw error })
    } catch (error) {
      record.pending = false; record.promise = Promise.reject(error)
    }
    record.promise.catch(() => {})
    return { record, result: wait(record.promise) }
  }
  const invoke = factory => wait(Promise.resolve().then(() => {
    remaining(deadline)
    return factory()
  }))
  const session = async (owner, page) => (await acquire(
    () => page ? owner.newCDPSession(page) : owner.newBrowserCDPSession(),
    async value => { await value.detach(); return true }).result)
  const targetInfo = async (owner, page) => {
    const owned = await session(owner, page)
    const reply = await invoke(() => owned.send('Target.getTargetInfo'))
    const value = reply?.targetInfo
    driverRequire(value?.type === 'page' && typeof value.targetId === 'string' && value.targetId.length > 0 &&
      value.targetId.length <= 128 && typeof value.browserContextId === 'string' &&
      value.browserContextId.length > 0 && value.browserContextId.length <= 512 && typeof value.url === 'string')
    return value
  }
  const refreshEndpoint = () => {
    const value = readNativeEndpoint(binding)
    driverRequire(driverSameIdentity(value.fileIdentity, endpoint.fileIdentity) && value.text === endpoint.text)
  }
  const closeProof = async end => {
    proofClosing = true
    if (requestAbort) requestAbort()
    const results = await wait(Promise.all(proof.map(retire)), end)
    observation.proofRetired = results.every(value => value === true) && proof.every(row => !row.pending)
    const handles = proof.filter(row => row.kind !== 'session')
    observation.proofHandlesRetired = handles.length > 0 && handles.every(row => row.retired === true)
    driverRequire(observation.proofRetired)
  }
  return {
    observation,
    async ownerBarrier() {
      remaining(deadline)
      driverRequire(/^[a-p]{32}$/.test(extensionId) && binding.check(context.browser(), deadline))
      observation.runtimeBound = true
      endpoint = readNativeEndpoint(binding)
      originalOptions = await targetInfo(context, options)
      driverRequire(originalOptions.url === options.url() && new URL(originalOptions.url).host === extensionId &&
        new URL(originalOptions.url).pathname === '/options.html')
      const rows = await invoke(() => nativeEndpointDescriptors(endpoint, abort => { requestAbort = abort }))
      const owned = rows.filter(row => row.url.startsWith('chrome-extension://' + extensionId + '/'))
      driverRequire(owned.length <= 8)
      const matches = owned.filter(row => row.id === originalOptions.targetId && row.url === originalOptions.url && row.type === 'page')
      driverRequire(matches.length === 1 && matches[0].webSocketDebuggerUrl ===
        'ws://127.0.0.1:' + endpoint.port + '/devtools/page/' + originalOptions.targetId)
      refreshEndpoint()
      observation.ownerEndpointMatched = true
    },
    async open(nativeContexts) {
      observation.checkpoint = 'native-target'
      remaining(deadline); refreshEndpoint()
      driverRequire(observation.ownerEndpointMatched === true && nativeContexts.length === 1)
      const originalBrowser = context.browser()
      const owned = await session(originalBrowser)
      const reply = await invoke(() => owned.send('Target.getTargets'))
      driverRequire(Array.isArray(reply?.targetInfos) && reply.targetInfos.length <= 128)
      const own = reply.targetInfos.filter(row => row && typeof row.url === 'string' &&
        row.url.startsWith('chrome-extension://' + extensionId + '/'))
      driverRequire(own.length <= 8)
      const matches = own.filter(row => row.type === 'page' && row.url === nativeContexts[0].documentUrl)
      driverRequire(matches.length === 1 && matches[0].browserContextId === originalOptions.browserContextId)
      nativeTarget = matches[0]
      observation.originalOwnerPageCount = context.pages().filter(page => page.url() === nativeContexts[0].documentUrl).length
      driverRequire(observation.originalOwnerPageCount <= 16 && observation.connectAttempts === 0)
      const acquired = acquire(() => {
        observation.connectAttempts += 1; observation.noDefaults = true
        return chromium.connectOverCDP('ws://127.0.0.1:' + endpoint.port + endpoint.browserPath,
          { noDefaults: true, timeout: remaining(deadline) })
      }, async browser => {
        await browser.close()
        return browser.isConnected() === false
      }, 'secondary')
      const browser = await acquired.result
      const contexts = browser.contexts()
      driverRequire(Array.isArray(contexts) && contexts.length === 1)
      const pages = contexts[0].pages()
      driverRequire(Array.isArray(pages) && pages.length <= 16)
      const candidates = pages.filter(page => page.url() === originalOptions.url)
      driverRequire(candidates.length === 1)
      const sameOptions = await targetInfo(contexts[0], candidates[0])
      driverRequire(sameOptions.targetId === originalOptions.targetId &&
        sameOptions.browserContextId === originalOptions.browserContextId)
      return contexts[0]
    },
    async joinDocument(driverContext, panel, nativeContexts, readContexts) {
      observation.checkpoint = 'document'
      const target = await targetInfo(driverContext, panel)
      driverRequire(target.targetId === nativeTarget.targetId && target.browserContextId === originalOptions.browserContextId &&
        target.url === nativeContexts[0].documentUrl && panel.url() === target.url)
      observation.targetContextMatched = true
      const document = await acquire(() => panel.evaluateHandle(() => document),
        async value => { await value.dispose(); return true }, 'document').result
      driverRequire(await invoke(() => panel.evaluate(value => value === document, document)))
      const nonce = 'tldw-uat-native-' + randomBytes(16).toString('hex')
      const receiver = acquire(() => options.evaluateHandle(({ name, id, url }) => {
        const ports = []
        let stopped = false, invalid = false, resolve
        const pending = new Promise(done => { resolve = done })
        const listener = port => {
          if (port.name !== name) return
          if (port.sender?.id !== id || port.sender?.url !== url) { invalid = true; resolve(null); return }
          ports.push(port)
          if (stopped) { try { port.disconnect() } catch { invalid = true }; return }
          resolve({ documentId: port.sender.documentId, count: ports.length })
        }
        chrome.runtime.onConnect.addListener(listener)
        return { wait: () => pending, retire() {
          stopped = true
          chrome.runtime.onConnect.removeListener(listener)
          let closed = true
          for (const port of ports) { try { port.disconnect() } catch { closed = false } }
          resolve(null)
          return { listenerRemoved: !chrome.runtime.onConnect.hasListener(listener),
            portsDisconnected: closed, count: ports.length, invalid }
        } }
      }, { name: nonce, id: extensionId, url: target.url }), async value => {
        let closed
        try { closed = await value.evaluate(receiver => receiver.retire()) }
        finally { await value.dispose() }
        observation.listenerRetired = closed?.listenerRemoved === true
        observation.receiverPortsRetired = closed?.portsDisconnected === true && closed.count === 1 && closed.invalid === false
        return observation.listenerRetired && observation.receiverPortsRetired
      }, 'receiver')
      receiverRecord = receiver.record
      const receiverHandle = await receiver.result
      const initiator = acquire(() => panel.evaluateHandle(name => {
        const port = chrome.runtime.connect({ name })
        let disconnected = false
        return { retire() { port.disconnect(); disconnected = true; return disconnected } }
      }, nonce), async value => {
        let closed
        try { closed = await value.evaluate(port => port.retire()) }
        finally { await value.dispose() }
        observation.initiatorRetired = closed === true
        return observation.initiatorRetired
      }, 'initiator')
      initiatorRecord = initiator.record
      await initiator.result
      const sender = await invoke(() => receiverHandle.evaluate(receiver => receiver.wait()))
      driverRequire(sender?.count === 1 && typeof sender.documentId === 'string' && sender.documentId.length <= 128)
      const live = (await invoke(readContexts)).filter(row => row.contextType === 'SIDE_PANEL' && row.documentUrl === target.url)
      driverRequire(live.length === 1 && live[0].contextId === nativeContexts[0].contextId &&
        live[0].documentId === nativeContexts[0].documentId && sender.documentId === live[0].documentId)
      observation.senderDocumentMatched = true
      driverRequire(await invoke(() => panel.evaluate(value => value === document, document)))
      observation.documentStable = true
      observation.checkpoint = 'proof-retirement'
      await closeProof(deadline)
      remaining(deadline); refreshEndpoint()
      driverRequire(receiverRecord.retired === true && initiatorRecord.retired === true)
      observation.withinAllowance = true; observation.status = 'ready'; observation.checkpoint = 'actions'
    },
    failed() { observation.status = 'failed'; observation.reason = 'operation-failed' },
    async close() {
      secondaryClosing = true
      let error
      try { await closeProof(caseDeadline) } catch (value) { error = value }
      if (secondary && observation.connectAttempts > 0) {
        try {
          observation.secondaryRetired = await wait(retire(secondary), caseDeadline)
          driverRequire(observation.secondaryRetired)
        } catch (value) { error ||= value }
      }
      if (error) { observation.status = 'failed'; observation.reason = 'cleanup-failed'; throw error }
    },
  }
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
  let context, publicPageObserver, nativeDriver, primaryError
  try {
    const nativeLaunchBinding = bindNativeDriverLaunch(process.env.UAT_NATIVE_PROFILE, chromium, nativeCapabilityDeadline)
    receipt.launchObservation.checkpoint = 'persistent-context'
    context = await chromium.launchPersistentContext(process.env.UAT_NATIVE_PROFILE, {
      channel: 'chromium', headless: false, viewport: null,
      ignoreDefaultArgs: ['--disable-extensions'],
      args: [`--disable-extensions-except=${extensionDir}`, `--load-extension=${extensionDir}`,
        '--remote-debugging-port=0', '--remote-debugging-address=127.0.0.1'],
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
    nativeDriver = createNativeDriver(context, options, extensionId, nativeLaunchBinding, nativeCapabilityDeadline)
    receipt.instrumentedDriverObservation = nativeDriver.observation
    await nativeDriver.ownerBarrier()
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
    const nativeDriverContext = await nativeDriver.open(receipt.nativeContexts)
    nativeDriverContext.pages().forEach(observeErrors)
    nativeDriverContext.on('page', observeErrors)
    receipt.phase = 'native-page'
    // A real panel must be exposed by the supported Page API. Never substitute a tab.
    try {
      await expect.poll(() => {
        receipt.nativePageCount = nativeDriverContext.pages().filter(page => isPanel(page.url())).length
        return receipt.nativePageCount
      },
        { timeout: 15_000 }).toBe(1)
    } catch (error) {
      await recordNativePageFailure(error, receipt, context, options, extensionId, nativeCapabilityDeadline)
    }
    const panel = nativeDriverContext.pages().find(page => isPanel(page.url()))
    await nativeDriver.joinDocument(nativeDriverContext, panel, receipt.nativeContexts, contexts)
    await expect(panel.locator('body')).toBeVisible({ timeout: 15_000 })
    await panel.locator('body').click({ position: { x: 4, y: 4 }, timeout: 15_000 })
    const pageIdentity = await panel.evaluate(async () => ({
      url: location.href, windowId: (await chrome.windows.getCurrent()).id,
      tabPresent: (await chrome.tabs.getCurrent()) !== undefined,
      focusedAfterClick: document.hasFocus(),
    }))
    const cdp = await nativeDriverContext.newCDPSession(panel)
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
    primaryError = error
    if (nativeDriver) nativeDriver.failed()
    if (receipt.launchObservation.outcome !== 'passed') {
      receipt.launchObservation.outcome = 'failed'
      receipt.launchObservation.exceptionClass = closedLaunchExceptionClass(error)
    }
    throw error
  } finally {
    if (publicPageObserver) receipt.publicPageObservation = publicPageObserver.finish()
    let cleanupFailure
    try { if (nativeDriver) await nativeDriver.close() }
    catch (failure) { cleanupFailure = failure }
    try {
      if (context) await context.close()
      receipt.contextClosed = true
      verifyArtifactSeal(extensionDir, before)
      receipt.artifactVerifiedAfter = true
    } catch (failure) {
      cleanupFailure ||= failure
    } finally {
      try {
        writeFileSync(process.env.UAT_NATIVE_RECEIPT, `${JSON.stringify(receipt)}\n`, { encoding: 'utf8', mode: 0o600 })
      } catch (failure) { cleanupFailure ||= failure }
    }
    if (cleanupFailure && !primaryError) throw cleanupFailure
  }
})
