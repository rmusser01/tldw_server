#!/usr/bin/env node
/**
 * Strict TypeScript ratchet for newly added frontend TS/TSX source files (ADR-325, TASK-16445).
 *
 * Enforces `strict: true` (0 errors) on every newly added `.ts`/`.tsx` source file under
 * `apps/packages/ui/src/` and `apps/tldw-frontend/pages/` (excluding tests, `.d.ts`, and
 * vendored assets), while filtering out diagnostics that belong to imported legacy files.
 * Fails closed on unreachable `--base` refs or non-parseable `tsc` crashes.
 */

import { spawnSync } from 'node:child_process'
import { existsSync, rmSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const DEFAULT_SCOPE_PREFIXES = ['apps/packages/ui/src/', 'apps/tldw-frontend/pages/']
const EXCLUDED_PATTERNS = [
  /(?:^|\/)__tests__\//,
  /\.(?:test|spec)\.[^/]+$/,
  /\.d\.ts$/,
  /^apps\/packages\/ui\/src\/public\//,
  /(?:^|\/)vendor\//
]
const AMBIENT_INCLUDES = [
  'next-env.d.ts',
  'vite-env.d.ts',
  '../packages/ui/src/ambient.d.ts',
  '../packages/ui/src/types/epubjs.d.ts',
  '../packages/ui/src/wxt-augment.d.ts'
]
const TSC_DIAGNOSTIC_RE = /^(.+?)\((\d+),(\d+)\):\s+error\s+(TS\d+):\s*(.*)$/

function normalizeRel(raw) {
  return raw.replaceAll('\\', '/').replace(/^\.\//, '')
}

function isScopedSourceFile(rel, scopePrefixes = DEFAULT_SCOPE_PREFIXES) {
  if (!rel.endsWith('.ts') && !rel.endsWith('.tsx')) return false
  if (!scopePrefixes.some((prefix) => rel.startsWith(prefix))) return false
  return !EXCLUDED_PATTERNS.some((pattern) => pattern.test(rel))
}

function runGit(repoRoot, args, { check = true } = {}) {
  const res = spawnSync('git', args, { cwd: repoRoot, encoding: 'utf8' })
  if (check && res.status !== 0) {
    const detail = (res.stderr || res.stdout || '').trim()
    throw new Error(`git ${args.join(' ')} failed (exit ${res.status}): ${detail}`)
  }
  return res
}

function resolveMergeBase(repoRoot, baseRef, headRef) {
  const targetHead = headRef || 'HEAD'
  if (baseRef) {
    runGit(repoRoot, ['cat-file', '-e', `${baseRef}^{commit}`])
    return runGit(repoRoot, ['merge-base', baseRef, targetHead]).stdout.trim()
  }
  for (const candidate of ['origin/dev', 'dev', 'origin/main', 'main']) {
    const probe = runGit(repoRoot, ['rev-parse', '--verify', `${candidate}^{commit}`], { check: false })
    if (probe.status === 0) {
      const mb = runGit(repoRoot, ['merge-base', candidate, targetHead], { check: false })
      if (mb.status === 0 && mb.stdout.trim()) return mb.stdout.trim()
    }
  }
  const head = runGit(repoRoot, ['rev-parse', '--verify', 'HEAD^{commit}'], { check: false })
  return head.status === 0 ? head.stdout.trim() : null
}

function discoverNewFiles(repoRoot, mergeBase, { headRef = null, explicitFiles = null, scopePrefixes = DEFAULT_SCOPE_PREFIXES } = {}) {
  if (explicitFiles && explicitFiles.length) {
    return [...new Set(explicitFiles.map(normalizeRel))]
      .filter((rel) => isScopedSourceFile(rel, scopePrefixes) && existsSync(path.join(repoRoot, rel)))
      .sort()
  }
  if (!mergeBase) return []

  const diffArgs = ['diff', '--name-only', '--diff-filter=A', '-z', mergeBase]
  if (headRef) diffArgs.push(headRef)
  const diffRes = spawnSync('git', diffArgs, { cwd: repoRoot })
  if (diffRes.status !== 0) {
    throw new Error(`git ${diffArgs.join(' ')} failed: ${diffRes.stderr.toString('utf8').trim()}`)
  }
  const found = new Set()
  for (const entry of diffRes.stdout.toString('utf8').split('\0')) {
    if (!entry) continue
    const rel = normalizeRel(entry)
    if (isScopedSourceFile(rel, scopePrefixes) && existsSync(path.join(repoRoot, rel))) {
      found.add(rel)
    }
  }
  if (!headRef) {
    const untrackedRes = spawnSync('git', ['ls-files', '--others', '--exclude-standard', '-z'], { cwd: repoRoot })
    if (untrackedRes.status !== 0) {
      throw new Error(`git ls-files failed: ${untrackedRes.stderr.toString('utf8').trim()}`)
    }
    for (const entry of untrackedRes.stdout.toString('utf8').split('\0')) {
      if (!entry) continue
      const rel = normalizeRel(entry)
      if (isScopedSourceFile(rel, scopePrefixes) && existsSync(path.join(repoRoot, rel))) {
        found.add(rel)
      }
    }
  }
  return [...found].sort()
}

/**
 * Check newly added sources in the requested checkout.
 * @param {object} options
 * @param {string} options.repoRoot
 * @param {string | null} [options.baseRef]
 * @param {string | null} [options.headRef]
 * @param {string[] | null} [options.explicitFiles]
 * @param {string[]} [options.scopePrefixes]
 * @param {string} [options.tscBin]
 */
export function runStrictTsRatchet({
  repoRoot,
  baseRef = null,
  headRef = null,
  explicitFiles = null,
  scopePrefixes = DEFAULT_SCOPE_PREFIXES,
  tscBin = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../node_modules/typescript/bin/tsc')
} = {}) {
  try {
    const resolvedRoot = path.resolve(repoRoot)
    const mergeBase = resolveMergeBase(resolvedRoot, baseRef, headRef)
    const checkedFiles = discoverNewFiles(resolvedRoot, mergeBase, {
      headRef,
      explicitFiles,
      scopePrefixes
    })
    if (!checkedFiles.length) {
      return { exitCode: 0, checkedFiles: [], errors: [], message: 'strict TS ratchet: no newly added frontend TS/TSX files; passed.' }
    }

    const frontendDir = path.join(resolvedRoot, 'apps/tldw-frontend')
    const baseTsconfig = path.join(frontendDir, 'tsconfig.json')
    if (!existsSync(baseTsconfig)) {
      throw new Error(`Missing tsconfig.json at ${baseTsconfig}`)
    }

    const includeEntries = [
      ...AMBIENT_INCLUDES.filter((rel) => existsSync(path.resolve(frontendDir, rel))),
      ...checkedFiles.map((rel) => path.relative(frontendDir, path.join(resolvedRoot, rel)).split(path.sep).join('/'))
    ]

    const tmpConfigPath = path.join(
      frontendDir,
      `.tmp-strict-ts-ratchet-${process.pid}-${Date.now()}.json`
    )
    const configPayload = {
      extends: './tsconfig.json',
      compilerOptions: {
        strict: true,
        noEmit: true,
        incremental: false
      },
      include: includeEntries,
      exclude: ['node_modules']
    }

    let proc
    try {
      writeFileSync(tmpConfigPath, `${JSON.stringify(configPayload, null, 2)}\n`, 'utf8')
      proc = spawnSync(
        process.execPath,
        [tscBin, '--noEmit', '--pretty', 'false', '--project', tmpConfigPath],
        { cwd: frontendDir, encoding: 'utf8', env: { ...process.env, NODE_OPTIONS: process.env.NODE_OPTIONS || '--max-old-space-size=8192' } }
      )
    } finally {
      rmSync(tmpConfigPath, { force: true })
    }

    if (proc.error) {
      throw new Error(`Failed to execute tsc: ${proc.error.message}`)
    }

    if (proc.signal) {
      throw new Error(`tsc was interrupted by ${proc.signal} before finishing the strict check`)
    }

    const targetAbs = new Set(checkedFiles.map((rel) => path.resolve(resolvedRoot, rel)))
    const output = `${proc.stdout || ''}\n${proc.stderr || ''}`
    const parsedErrors = []
    const relevantErrors = []

    for (const line of output.split(/\r?\n/)) {
      const match = line.match(TSC_DIAGNOSTIC_RE)
      if (!match) continue
      const [, rawFile, lineNo, colNo, code, msg] = match
      const absFile = path.resolve(frontendDir, rawFile)
      const relFromRepo = path.relative(resolvedRoot, absFile).split(path.sep).join('/')
      const formatted = `${relFromRepo}:${lineNo}:${colNo} - error ${code}: ${msg}`
      parsedErrors.push(formatted)
      if (targetAbs.has(absFile)) {
        relevantErrors.push(formatted)
      }
    }

    if (proc.status !== 0 && parsedErrors.length === 0) {
      throw new Error(`tsc exited ${proc.status} without parseable diagnostics: ${output.trim().slice(0, 600)}`)
    }

    if (relevantErrors.length > 0) {
      return {
        exitCode: 1,
        checkedFiles,
        errors: relevantErrors,
        message: `strict TS ratchet FAILED: ${relevantErrors.length} strict error(s) in ${checkedFiles.length} newly added file(s).`
      }
    }

    return {
      exitCode: 0,
      checkedFiles,
      errors: [],
      message: `strict TS ratchet: ${checkedFiles.length} newly added file(s) passed strict: true checks.`
    }
  } catch (error) {
    return {
      exitCode: 2,
      checkedFiles: [],
      errors: [],
      message: `strict TS ratchet ERROR (fail-closed): ${error instanceof Error ? error.message : String(error)}`
    }
  }
}

function parseCliArgs(argv) {
  const opts = { baseRef: null, headRef: null, explicitFiles: null }
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--base' && argv[i + 1]) {
      opts.baseRef = argv[++i]
    } else if (arg === '--head' && argv[i + 1]) {
      opts.headRef = argv[++i]
    } else if (arg === '--files') {
      opts.explicitFiles = argv.slice(i + 1)
      break
    }
  }
  return opts
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const repoRoot = runGit(process.cwd(), ['rev-parse', '--show-toplevel']).stdout.trim()
  const cli = parseCliArgs(process.argv.slice(2))
  const result = runStrictTsRatchet({ repoRoot, ...cli })
  for (const err of result.errors) {
    console.error(err)
  }
  const out = result.exitCode === 0 ? console.log : console.error
  out(result.message)
  process.exitCode = result.exitCode
}
