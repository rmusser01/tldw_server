// @vitest-environment node
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import {
  checkImportBoundaries,
  checkImportCycles,
  findImportBoundaryViolations,
  findImportCycles
} from '../check-ui-import-cycles.mjs'

const roots: string[] = []

function fixture(sources: Record<string, string>) {
  const uiRoot = mkdtempSync(path.join(tmpdir(), 'ui-import-cycles-'))
  roots.push(uiRoot)
  const tsconfig = {
    compilerOptions: { module: 'ESNext', moduleResolution: 'Bundler', jsx: 'react-jsx', baseUrl: './src', paths: { '@/*': ['./*'] } },
    include: ['src/**/*']
  }
  writeFileSync(path.join(uiRoot, 'tsconfig.json'), JSON.stringify(tsconfig))
  for (const [file, source] of Object.entries(sources)) {
    mkdirSync(path.dirname(path.join(uiRoot, 'src', file)), { recursive: true })
    writeFileSync(path.join(uiRoot, 'src', file), source)
  }
  return uiRoot
}

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true })
})

// One runtime cycle through an alias and a relative path, plus edges that compile away.
const base = {
  'a.ts': 'import { b } from "@/b"\nexport const a = () => b',
  'b.ts': 'import { a } from "./a"\nexport const b = () => a',
  'type-only/c.ts': 'import type { D } from "./d"\nexport const c = (d: D) => d',
  'type-only/d.ts': 'import { c } from "./c"\nexport type D = typeof c',
  'type-only/e.ts': 'import { type F } from "./f"\nexport const e = (f: F) => f',
  'type-only/f.ts': 'export type { E } from "./e"\nexport { type e as F } from "./e"',
  'lazy/g.ts': 'export const g = () => import("./h")',
  'lazy/h.ts': 'import { g } from "./g"\nexport const h = g',
  'ambient.d.ts': 'import { a } from "./a"\ndeclare global { const seeded: typeof a }'
}

const check = (sources: Record<string, string>, baseline: string[][]) =>
  checkImportCycles(findImportCycles(fixture(sources)), baseline)

describe('shared UI import-cycle ratchet', () => {
  it('counts runtime cycles only, resolving aliases', () => {
    expect(findImportCycles(fixture(base))).toMatchObject({ cycles: [['a.ts', 'b.ts']], unresolved: [] })
  })
  it('passes at the baseline and when a baselined cycle shrinks', () => {
    expect(check(base, [['a.ts', 'b.ts']])).toEqual([])
    expect(check(base, [['a.ts', 'b.ts', 'gone.ts']])).toEqual([])
  })
  it('rejects a seeded new cycle, including one closed by a re-export', () => {
    const failures = check(
      { ...base, 'j.ts': 'export * from "./k"\nexport const j = 1', 'k.ts': 'import { j } from "./j"\nexport const k = j' },
      [['a.ts', 'b.ts']]
    )
    expect(failures).toEqual([expect.stringMatching(/^New or grown import cycle of 2 files.*\n {2}j\.ts {2}\(not in BASELINE\)\n {2}k\.ts/)])
  })
  it('rejects a baselined cycle that grew, naming the new member', () => {
    const failures = check(
      { ...base, 'b.ts': 'import { a } from "./a"\nimport "./l"\nexport const b = () => a', 'l.ts': 'import "./b"' },
      [['a.ts', 'b.ts']]
    )
    expect(failures).toEqual([expect.stringContaining('l.ts  (not in BASELINE)')])
  })
  it('rejects trading a baselined cycle for a new one of the same size', () => {
    const failures = check(
      {
        ...base,
        'b.ts': 'export const b = () => 1',
        'j.ts': 'import { k } from "./k"\nexport const j = k',
        'k.ts': 'import { j } from "./j"\nexport const k = j'
      },
      [['a.ts', 'b.ts']]
    )
    expect(failures).toEqual([
      expect.stringMatching(/^New or grown import cycle of 2 files/),
      expect.stringMatching(/^Stale baseline: this cycle is gone; delete its BASELINE entry in scripts\/check-ui-import-cycles\.mjs/)
    ])
  })
  it('rejects a stale baseline entry once its cycle is gone', () => {
    expect(check(base, [['a.ts', 'b.ts'], ['x.ts', 'y.ts']])).toEqual([
      expect.stringMatching(/^Stale baseline: .*\n {2}x\.ts\n {2}y\.ts$/)
    ])
  })
  it('rejects a local import that resolves to no file, but not assets or packages', () => {
    const sources = {
      ...base,
      'm.ts': 'import { z } from "./missing"\nimport "./style.css"\nimport logo from "@/logo.svg?url"\nimport "react"\nexport const m = [z, logo]'
    }
    expect(check(sources, [['a.ts', 'b.ts']])).toEqual([
      'm.ts imports "./missing", which resolves to no file: fix the path. An import this script cannot resolve is an edge it cannot check.'
    ])
  })
})

// A store and a config service that reach the API client only lazily or as types, across one leaf.
const bounded = {
  'store/connection.tsx': 'import { svc } from "@/services/tldw/config-service"\nexport const load = () => import("@/services/tldw/TldwApiClient")\nexport const store = svc',
  'services/tldw/config-service.ts': 'import type { C } from "@/services/tldw/TldwApiClient"\nimport { leaf } from "./leaf"\nexport const svc = (c: C) => leaf',
  'services/tldw/leaf.ts': 'export const leaf = 1',
  'services/tldw/TldwApiClient.ts': 'import { media } from "./domains/media"\nexport type C = { id: number }\nexport const client = media',
  'services/tldw/domains/media.ts': 'export const media = 1',
  'services/tldw/index.ts': 'export * from "./TldwApiClient"'
}
const clientGraph = ['services/tldw/TldwApiClient.ts', 'services/tldw/index.ts', 'services/tldw/domains/']
const boundaries = [
  { entry: 'services/tldw/config-service.ts', forbidden: clientGraph },
  { entry: 'store/connection.tsx', forbidden: clientGraph }
]
const checkBoundaries = (sources: Record<string, string>, rules = boundaries) =>
  checkImportBoundaries(findImportBoundaryViolations(fixture(sources), rules))

describe('shared UI import boundaries', () => {
  it('passes when the client is reached only lazily or as types', () => {
    expect(checkBoundaries(bounded)).toEqual([])
  })
  it('reports one finding per forbidden module of each boundary, with the shortest import chain', () => {
    const failures = checkBoundaries({
      ...bounded,
      'services/tldw/leaf.ts': 'import { client } from "@/services/tldw/index"\nexport const leaf = client'
    })
    expect(failures).toEqual([
      expect.stringMatching(
        /^Import boundary violated: services\/tldw\/config-service\.ts statically reaches services\/tldw\/TldwApiClient\.ts through\n {4}services\/tldw\/config-service\.ts -> services\/tldw\/leaf\.ts -> services\/tldw\/index\.ts -> services\/tldw\/TldwApiClient\.ts\n/
      ),
      expect.stringMatching(
        /^Import boundary violated: services\/tldw\/config-service\.ts statically reaches services\/tldw\/index\.ts through\n {4}services\/tldw\/config-service\.ts -> services\/tldw\/leaf\.ts -> services\/tldw\/index\.ts\n/
      ),
      expect.stringMatching(
        /^Import boundary violated: services\/tldw\/config-service\.ts statically reaches services\/tldw\/domains\/ through\n {4}services\/tldw\/config-service\.ts -> services\/tldw\/leaf\.ts -> services\/tldw\/index\.ts -> services\/tldw\/TldwApiClient\.ts -> services\/tldw\/domains\/media\.ts\n/
      ),
      expect.stringMatching(
        /^Import boundary violated: store\/connection\.tsx statically reaches services\/tldw\/TldwApiClient\.ts through\n {4}store\/connection\.tsx -> services\/tldw\/config-service\.ts -> services\/tldw\/leaf\.ts -> services\/tldw\/index\.ts -> services\/tldw\/TldwApiClient\.ts\n/
      ),
      expect.stringMatching(/^Import boundary violated: store\/connection\.tsx statically reaches services\/tldw\/index\.ts through\n/),
      expect.stringMatching(/^Import boundary violated: store\/connection\.tsx statically reaches services\/tldw\/domains\/ through\n/)
    ])
  })
  it('names a direct static import of the client as a one-edge chain', () => {
    const [first] = checkBoundaries({
      ...bounded,
      'store/connection.tsx': 'import { client } from "@/services/tldw/TldwApiClient"\nexport const store = client'
    })
    expect(first).toMatch(
      /^Import boundary violated: store\/connection\.tsx statically reaches services\/tldw\/TldwApiClient\.ts through\n {4}store\/connection\.tsx -> services\/tldw\/TldwApiClient\.ts\n/
    )
  })
  it('reports a boundary whose entry resolves to no file, so a rename cannot drop it', () => {
    expect(
      checkBoundaries(bounded, [...boundaries, { entry: 'store/renamed.tsx', forbidden: clientGraph }])
    ).toEqual([
      'Import boundary entry store/renamed.tsx resolves to no file in scripts/check-ui-import-cycles.mjs: update or delete its BOUNDARIES entry in this PR.'
    ])
  })
})
