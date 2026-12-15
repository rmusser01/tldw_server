// @vitest-environment node
import { execFileSync } from 'node:child_process'
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { runStrictTsRatchet } from '../check-strict-ts-ratchet.mjs'

const tempDirs: string[] = []
const tscBin = path.resolve('node_modules/typescript/bin/tsc')

function git(cwd: string, ...args: string[]): string {
  return execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
}

function createFixtureRepo(): { repoRoot: string; baseSha: string } {
  const repoRoot = mkdtempSync(path.join(tmpdir(), 'strict-ts-ratchet-'))
  tempDirs.push(repoRoot)
  git(repoRoot, 'init', '-b', 'main')
  git(repoRoot, 'config', 'user.email', 'test@example.com')
  git(repoRoot, 'config', 'user.name', 'Test User')

  mkdirSync(path.join(repoRoot, 'apps/tldw-frontend/pages'), { recursive: true })
  mkdirSync(path.join(repoRoot, 'apps/packages/ui/src/utils'), { recursive: true })

  writeFileSync(
    path.join(repoRoot, 'apps/tldw-frontend/tsconfig.json'),
    JSON.stringify(
      {
        compilerOptions: {
          target: 'ES2020',
          module: 'esnext',
          moduleResolution: 'bundler',
          strict: false,
          noEmit: true,
          skipLibCheck: true,
          jsx: 'react-jsx'
        }
      },
      null,
      2
    )
  )

  // Legacy file with strict violations (implicit any + null deref) committed on base
  writeFileSync(
    path.join(repoRoot, 'apps/packages/ui/src/utils/legacy.ts'),
    'export function legacyLen(x) {\n  const s: string | null = null\n  return s.length + x\n}\n'
  )

  git(repoRoot, 'add', '.')
  git(repoRoot, 'commit', '-m', 'base')
  const baseSha = git(repoRoot, 'rev-parse', 'HEAD')
  return { repoRoot, baseSha }
}

afterEach(() => {
  for (const dir of tempDirs.splice(0)) rmSync(dir, { recursive: true, force: true })
})

describe('strict TypeScript ratchet on new frontend files', () => {
  it('passes when no new frontend TS/TSX files were added', () => {
    const { repoRoot, baseSha } = createFixtureRepo()
    // Editing a legacy file with pre-existing strict issues does not fail the new-file ratchet
    writeFileSync(
      path.join(repoRoot, 'apps/packages/ui/src/utils/legacy.ts'),
      'export function legacyLen(x) {\n  const s: string | null = null\n  return s.length + x + 1\n}\n'
    )
    const res = runStrictTsRatchet({ repoRoot, baseRef: baseSha, tscBin })
    expect(res.exitCode).toBe(0)
    expect(res.checkedFiles).toEqual([])
  })

  it('passes when a newly added file compiles cleanly under strict: true', () => {
    const { repoRoot, baseSha } = createFixtureRepo()
    writeFileSync(
      path.join(repoRoot, 'apps/packages/ui/src/utils/strictClean.ts'),
      'export function greet(name: string | null): string {\n  return name ? `hi ${name}` : "hi"\n}\n'
    )
    const res = runStrictTsRatchet({ repoRoot, baseRef: baseSha, tscBin })
    expect(res.exitCode).toBe(0)
    expect(res.checkedFiles).toEqual(['apps/packages/ui/src/utils/strictClean.ts'])
  })

  it('fails when a newly added file has strict TypeScript errors', () => {
    const { repoRoot, baseSha } = createFixtureRepo()
    writeFileSync(
      path.join(repoRoot, 'apps/packages/ui/src/utils/strictDirty.ts'),
      'export function bad(x) {\n  const s: string | null = null\n  return s.length + x\n}\n'
    )
    const res = runStrictTsRatchet({ repoRoot, baseRef: baseSha, tscBin })
    expect(res.exitCode).toBe(1)
    expect(res.errors.length).toBeGreaterThanOrEqual(2)
    expect(res.errors.every((e) => e.includes('strictDirty.ts'))).toBe(true)
  })

  it('ignores strict errors inside imported legacy files when checking a new strict-clean file', () => {
    const { repoRoot, baseSha } = createFixtureRepo()
    writeFileSync(
      path.join(repoRoot, 'apps/packages/ui/src/utils/wrapper.ts'),
      'import { legacyLen } from "./legacy"\nexport function callLegacy(n: number): number {\n  return Number(legacyLen(n))\n}\n'
    )
    const res = runStrictTsRatchet({ repoRoot, baseRef: baseSha, tscBin })
    expect(res.exitCode).toBe(0)
    expect(res.checkedFiles).toEqual(['apps/packages/ui/src/utils/wrapper.ts'])
  })

  it('fails closed if tsc is interrupted after reporting a legacy diagnostic', () => {
    const { repoRoot, baseSha } = createFixtureRepo()
    writeFileSync(path.join(repoRoot, 'apps/tldw-frontend/pages/new.ts'), 'export const n = 1')
    const interrupted = path.join(repoRoot, 'interrupted.cjs')
    writeFileSync(
      interrupted,
      `console.log('../packages/ui/src/utils/legacy.ts(1,27): error TS7006: Implicit any')
       process.kill(process.pid, 'SIGTERM')`
    )
    const res = runStrictTsRatchet({ repoRoot, baseRef: baseSha, tscBin: interrupted })
    expect(res.exitCode).toBe(2)
  })

  it('fails closed when --base ref is unreachable', () => {
    const { repoRoot } = createFixtureRepo()
    const res = runStrictTsRatchet({
      repoRoot,
      baseRef: 'deadbeefdeadbeefdeadbeefdeadbeefdeadbeef',
      tscBin
    })
    expect(res.exitCode).toBe(2)
  })
})
