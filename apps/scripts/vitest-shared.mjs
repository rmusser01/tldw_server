import path from 'node:path'
import { fileURLToPath } from 'node:url'

// What the three vitest configs state identically: packages/ui/vitest.config.ts, and in
// tldw-frontend vitest.config.ts and vitest.extension.config.ts. All three run the shared UI
// test files. A config takes what it shares from here and adds only its own part: which packages
// the extension-only imports resolve to, and which setup file runs.

const appsRoot = path.dirname(path.dirname(fileURLToPath(import.meta.url)))
const webUiRoot = path.join(appsRoot, 'tldw-frontend')

export const uiSource = path.join(appsRoot, 'packages/ui/src')

/** The shared UI source, under the two spellings every config resolves. */
export const uiSourceAliases = { '@': uiSource, '~': uiSource }

/** The same, plus the package name the WebUI imports it under. */
export const sharedUiAliases = { '@tldw/ui': uiSource, ...uiSourceAliases }

const webUiPackageEntrypoints = Object.assign(Object.create(null), {
  '@tanstack/react-virtual': '@tanstack/react-virtual/dist/esm/index.js'
})

/** A package that is installed once, under the WebUI. */
export const webUiPackage = name =>
  path.join(
    webUiRoot,
    'node_modules',
    Object.hasOwn(webUiPackageEntrypoints, name)
      ? webUiPackageEntrypoints[name]
      : name
  )

/** Alias entries for packages that are installed once, under the WebUI. */
export const webUiPackageAliases = names =>
  Object.fromEntries(names.map(name => [name, webUiPackage(name)]))

/** The WebUI's stand-ins for packages that only exist inside an extension. */
export const webUiShimAliases = {
  '@plasmohq/storage/hook': path.join(
    webUiRoot,
    'extension/shims/plasmo-storage-hook.tsx'
  ),
  '@plasmohq/storage': path.join(webUiRoot, 'extension/shims/plasmo-storage.ts'),
  'wxt/browser': path.join(webUiRoot, 'extension/shims/wxt-browser.ts')
}

/** The shared UI's test files, as seen from the WebUI's directory. */
export const sharedUiTestFiles = [
  '../packages/ui/src/**/__tests__/**/*.test.{ts,tsx}',
  '../packages/ui/src/**/__tests__/**/*.spec.{ts,tsx}'
]

/** v8 coverage with no thresholds, reported even when a test fails (audit F4). */
export const reportOnlyCoverage = (include, exclude) => ({
  provider: 'v8',
  reporter: ['text-summary', 'json-summary'],
  include,
  exclude,
  // Report-only (no thresholds): pre-existing test failures must not
  // suppress the summary, since vitest v8's default is to skip the
  // coverage report when any test fails (audit F4).
  reportOnFailure: true
})
