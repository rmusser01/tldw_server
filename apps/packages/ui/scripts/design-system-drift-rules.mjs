import { posix } from "node:path"
import ts from "typescript"
import postcss from "postcss"
import colors from "tailwindcss/colors.js"
import defaultTheme from "tailwindcss/defaultTheme.js"
import { JSDOM } from "jsdom"

/** @typedef {"shared-ui" | "webui" | "extension" | "admin-ui"} Surface */
/** @typedef {{path:string, code:string, message:string, severity:"error"|"coverage", line?:number, column?:number}} Diagnostic */
/** @typedef {{path:string, start:number, end:number, owner:string, kind:string}} Definition */
/** @typedef {{path:string, surface:Surface, line:number, column:number, rule:"literal-color"|"palette-color"|"custom-radius"|"layout-value"|"arbitrary-font-size"|"control-height"|"control-radius", value:string, owner:string|null, classification:"token-review"|"radius-review"|"layout-review", reason:string, suggestion?:string}} Finding */
/** @typedef {{findings:Finding[], definitions:Definition[], diagnostics:Diagnostic[]}} Analysis */
/** @typedef {{surfaces:Record<Surface, {semanticColors:Set<string>, semanticTextColors?:Set<string>, declaredColorNames?:Set<string>, nonColorUtilityNames?:Set<string>, cssVariables:Set<string>, radiusClasses:Set<string>, radiusValues:Set<string>, definitionPaths:string[]}>, definitionScopes:Definition[], diagnostics:Diagnostic[]}} Authority */

const colorProbe = new JSDOM("").window.document.createElement("span").style
const jsxEntities = new Map()
const namedColors = new Map()
// A default utility name can overlap a color from a different theme.
const defaultUtilityNames = new Set(Object.values(defaultTheme)
  .filter(value => value && typeof value === "object").flatMap(Object.keys))
const allowed = new Set([
  "transparent", "currentcolor", "inherit", "initial", "unset", "revert", "revert-layer",
  "accentcolor", "accentcolortext", "activetext", "buttonborder", "buttonface", "buttontext",
  "canvas", "canvastext", "field", "fieldtext", "graytext", "highlight", "highlighttext",
  "linktext", "mark", "marktext", "selecteditem", "selecteditemtext", "visitedtext",
  // Deprecated system colors still carry platform semantics in legacy stylesheets.
  "activeborder", "activecaption", "appworkspace", "background", "buttonhighlight", "buttonshadow",
  "captiontext", "inactiveborder", "inactivecaption", "inactivecaptiontext", "infobackground", "infotext",
  "menu", "menutext", "scrollbar", "threeddarkshadow", "threedface", "threedhighlight",
  "threedlightshadow", "threedshadow", "window", "windowframe", "windowtext"
])
const colorFunctions = new Set(["rgb", "rgba", "hsl", "hsla", "hwb", "lab", "lch", "oklab", "oklch", "color", "color-mix", "light-dark"])
const compositions = new Set(["cn", "clsx", "classNames", "cva"])
const isJsxStylingProp = name =>
  name === "class" || name === "className" || name === "classNames" || name === "style" || name.endsWith("ClassName")
const classWhitespace = /[ \t\n\r\f]/
const layoutProperty = /^(?:(?:min-|max-)?(?:width|height|inline-size|block-size)|(?:margin|padding|inset)(?:-(?:top|right|bottom|left|inline|block)(?:-(?:start|end))?)?|(?:row-|column-)?gap|top|right|bottom|left|z-index|grid-template(?:-columns|-rows|-areas)?)$/
const radiusProperty = /^border-(?:(?:top-left|top-right|bottom-left|bottom-right|start-start|start-end|end-start|end-end)-)?radius$/
const colorProperty = /^(?:color|background(?:-color|-image)?|(?:border(?:-(?:top|right|bottom|left|inline|block)(?:-(?:start|end))?)?|outline|text-decoration|column-rule)(?:-color)?|(?:box|text)-shadow|fill|stroke|(?:caret|accent|stop|flood|lighting)-color|text-emphasis(?:-color)?)$/
const colorUtility = /^(text|bg|border(?:-[trblxyse])?|ring(?:-offset)?|outline|divide(?:-[xy])?|placeholder|decoration|fill|stroke|shadow|from|via|to)-(.+)$/
const layoutUtility = /^(?:-)?(?:[mp][trblxyse]?|space-[xy]|gap(?:-[xy])?|(?:min-|max-)?[wh]|size|inset(?:-[xy])?|top|right|bottom|left|start|end|z|grid-cols|grid-rows|auto-cols|auto-rows)-\[/
const fixedLength = /^((?:\d*\.)?\d+)(px|rem)$/i
// Default controls are 28/32/40px. Preserve the 44px touch target (AX-16).
const controlHeights = new Set([28, 32, 40, 44])
const controlsByModule = new Map([
  ["antd", new Set(["Button", "Input", "Input.Password", "Input.Search", "Input.TextArea", "InputNumber", "Radio.Button", "Segmented", "Select"])],
  ["react-router-dom", new Set(["Link", "NavLink"])]
])
const inputTypes = new Set(["text", "search", "email", "password", "tel", "url", "number", "submit", "reset", "button"])
function nativeControlKind(tag, type) {
  if (tag === "textarea") return "multiline"
  const single = tag === "button" || tag === "select" || tag === "a" || tag === "summary" ||
    (tag === "input" && inputTypes.has(type?.toLowerCase()))
  return single ? "single" : null
}
const findingReasons = {
  "control-radius": "Use the theme radius (rounded-lg) on controls. Flatten only joined edges.",
  "control-height": "Review against the 28, 32 and 40px control scale. Preserve larger touch targets.",
  "literal-color": "Literal color needs semantic token review.",
  "palette-color": "Direct palette color bypasses semantic color tokens.",
  "custom-radius": "Radius is outside the surface's documented scale.",
  "layout-value": "Explicit layout geometry needs contextual review, not automatic replacement.",
  "arbitrary-font-size": "Use a named font size from the shared type scale."
}

/** Split only outside brackets, parentheses and quotes, preserving source offsets. */
function split(value, separators = /\s/) {
  const parts = []
  let start = 0
  let depth = 0
  let quote = null
  for (let i = 0; i <= value.length; i++) {
    const char = value[i]
    if (char === "\\") { i++; continue }
    if (quote) { if (char === quote) quote = null; continue }
    if (char === '"' || char === "'") { quote = char; continue }
    if (char === "[" || char === "(") depth++
    if (char === "]" || char === ")") depth--
    if (i === value.length || (depth === 0 && separators.test(char))) {
      if (i > start) parts.push({ value: value.slice(start, i), start, end: i })
      start = i + 1
    }
  }
  return parts
}

function fixedLengthPx(value) {
  const fixed = fixedLength.exec(value)
  if (!fixed) return undefined
  return Number(fixed[1]) * (fixed[2].toLowerCase() === "rem" ? 16 : 1)
}

function utilityHeightPx(base) {
  const step = /^(?:h|min-h|size)-(\d+(?:\.\d+)?)$/.exec(base)?.[1]
  if (step && Object.hasOwn(defaultTheme.spacing, step)) return Number(step) * 4

  const length = /^(?:(?:h|min-h|size)-\[(?:length:)?|\[(?:min-)?height:)(.+)\]$/i.exec(base)?.[1]
  return length && fixedLengthPx(length)
}

/** Compare inline lengths and Tailwind spacing at the design scale's 16px root. */
export function controlHeightPx(value) {
  const base = split(value, /:/).at(-1)?.value.replace(/^!|!$/g, "") ?? ""
  return fixedLengthPx(value) ?? utilityHeightPx(base)
}

function targetsControlRoot({ value }) {
  // A standalone at-rule keeps the utility on the control unless it wraps a selector.
  if (value.startsWith("[")) return /^\[@[^{}&]+\]$/.test(value)
  return !/^(?:\*|before$|after$|file$)/.test(value)
}

function isNamedColor(value) {
  if (!namedColors.has(value)) {
    colorProbe.color = ""
    colorProbe.color = value
    namedColors.set(value, colorProbe.color !== "" && !allowed.has(value))
  }
  return namedColors.get(value)
}

function kebab(value) {
  return value.replace(/[A-Z]/g, char => `-${char.toLowerCase()}`).replace(/^ms-/, "-ms-")
}

function normalizeRadius(value) {
  return value.trim().replace(/^var\(/i, "var(").replace(/^(-?(?:\d+\.?\d*|\.\d+))([a-z%]*)$/i, (_, number, unit) => Number(number) === 0 ? "0" : `${Number(number)}${unit.toLowerCase()}`)
}

function decodeJsxName(entity) {
  if (!jsxEntities.has(entity)) {
    // Transform a single matched entity, not the product source. HTML recognizes extra names.
    const { outputText } = ts.transpileModule(`<span value="${entity}" />`, {
      fileName: "entity.tsx",
      compilerOptions: { jsx: ts.JsxEmit.React, target: ts.ScriptTarget.Latest },
    })
    const statement = ts.createSourceFile("entity.js", outputText, ts.ScriptTarget.Latest).statements.find(ts.isExpressionStatement)
    jsxEntities.set(entity, statement?.expression.arguments?.[1]?.properties?.[0]?.initializer?.text ?? entity)
  }
  return jsxEntities.get(entity)
}

function maskCssComments(value) {
  return value.replace(/"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\/\*[\s\S]*?\*\//g, token => token.startsWith("/*") ? token.replace(/[^\r\n]/g, " ") : token)
}

/** Analyze styling syntax only; analyzed application code is never evaluated.
 * @param {{path:string, source:string, authority:Authority, onUtility?:(base:string, line:number, control:boolean, parts:ReadonlyArray<{value:string}>, prefix:string) => void}} input
 * @returns {Analysis}
 */
export function analyzeDriftSource({ path, source, authority, onUtility }) {
  const surface = path.startsWith("apps/tldw-frontend/") ? "webui" : path.startsWith("apps/extension/") ? "extension" : path.startsWith("admin-ui/") ? "admin-ui" : "shared-ui"
  const tokens = authority.surfaces[surface]
  const otherColorNames = new Set(Object.values(authority.surfaces)
    .flatMap(other => other !== tokens && other.declaredColorNames ? [...other.declaredColorNames] : []))
  const definitions = authority.definitionScopes.filter(scope => scope.path === path)
  /** @type {Analysis} */
  const result = { findings: [], definitions: [...definitions].sort((a, b) => a.start - b.start || a.end - b.end), diagnostics: [] }
  const seen = new Set()
  const scriptKind = /\.(?:tsx|jsx|js)$/.test(path) ? ts.ScriptKind.TSX : ts.ScriptKind.TS
  const ast = /\.(?:css|html)$/.test(path) ? null : ts.createSourceFile(path, source, ts.ScriptTarget.Latest, true, scriptKind)
  const lineStarts = [0]
  if (!ast) for (let i = 0; i < source.length; i++) if (source[i] === "\n") lineStarts.push(i + 1)
  function location(offset) {
    if (ast) {
      const { line, character } = ast.getLineAndCharacterOfPosition(offset)
      return { line: line + 1, column: character + 1 }
    }
    let low = 0
    let high = lineStarts.length
    while (low + 1 < high) {
      const mid = (low + high) >>> 1
      if (lineStarts[mid] <= offset) low = mid
      else high = mid
    }
    return { line: low + 1, column: offset - lineStarts[low] + 1 }
  }
  function diagnostic(offset, code, message, severity = "coverage") {
    const key = `${code}:${offset}:${message}`
    if (seen.has(key)) return
    seen.add(key)
    result.diagnostics.push({ path, code, message, severity, ...location(offset) })
  }
  function finding(rule, value, offset, owner) {
    if (definitions.some(scope => offset >= scope.start && offset < scope.end)) return
    const key = `${rule}:${offset}:${value}`
    if (seen.has(key)) return
    seen.add(key)
    const classification = rule === "layout-value" ? "layout-review" : rule.endsWith("-radius") ? "radius-review" : "token-review"
    result.findings.push({ path, surface, ...location(offset), rule, value, owner, classification, reason: findingReasons[rule] })
  }
  const radii = new Set([...tokens.radiusValues].map(normalizeRadius))
  const positionAt = offset => typeof offset === "function" ? offset : index => offset + index

  function variables(value, offset) {
    const at = positionAt(offset)
    for (const match of value.matchAll(/var\(\s*(--[\w-]+)/g)) {
      if (!tokens.cssVariables.has(match[1])) diagnostic(at(match.index), "unresolved-variable", "CSS variable is not in this surface's token authority.")
    }
  }

  // Walk CSS values without looking inside strings, comments, or URL payloads.
  function colorsIn(value, offset, owner, utility, named = true) {
    const at = positionAt(offset)
    const emit = (color, start) => finding("literal-color", utility ?? color, at(utility ? 0 : start), owner)
    for (let i = 0; i < value.length;) {
      const char = value[i]
      if (char === "\\") { i += 2; continue }
      if (char === '"' || char === "'") {
        const quote = char
        for (i++; i < value.length; i++) {
          if (value[i] === "\\") i++
          else if (value[i] === quote) { i++; break }
        }
        continue
      }
      if (value.startsWith("/*", i)) {
        const end = value.indexOf("*/", i + 2)
        i = end < 0 ? value.length : end + 2
        continue
      }
      const hex = value.slice(i).match(/^#[\da-f]{3,8}(?![\w-])/i)
      if (hex && [4, 5, 7, 9].includes(hex[0].length)) { emit(hex[0], i); i += hex[0].length; continue }
      const identifier = value.slice(i).match(/^-?[_a-zA-Z][\w-]*/)
      if (!identifier) { i++; continue }
      const word = identifier[0]
      const start = i
      i += word.length
      if (value[i] === "(") {
        let depth = 1
        let quote = null
        let end = i + 1
        for (; end < value.length && depth; end++) {
          if (value[end] === "\\") { end++; continue }
          if (quote) { if (value[end] === quote) quote = null; continue }
          if (value[end] === '"' || value[end] === "'") { quote = value[end]; continue }
          if (value[end] === "(") depth++
          if (value[end] === ")") depth--
        }
        const name = word.toLowerCase()
        const body = value.slice(i + 1, end - 1)
        if (name === "url" || name === "paint") { i = end; continue }
        if (name === "var") {
          const args = split(body, /,/)
          const variable = args[0]?.value.trim()
          if (named && !tokens.cssVariables.has(variable)) diagnostic(at(start), "unresolved-variable", "CSS variable is not in this surface's token authority.")
          const comma = args[1]?.start
          if (comma !== undefined) colorsIn(body.slice(comma), index => at(utility ? 0 : i + 1 + comma + index), owner, utility, named)
          i = end
          continue
        }
        let channels = /^(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch|color)$/.test(name) ? split(body, /\//)[0]?.value ?? "" : body
        if (/^(?:rgba?|hsla?)$/.test(name)) channels = split(channels, /,/).slice(0, 3).map(part => part.value).join(",")
        if (colorFunctions.has(name) && !/\bvar\s*\(/.test(channels) && name !== "light-dark") {
          emit(value.slice(start, end), start)
          i = end
          continue
        }
        // Other functions (gradients, semantic hsl/rgb wrappers) expose their arguments.
        continue
      }
      if (named && !allowed.has(word.toLowerCase()) && isNamedColor(word.toLowerCase())) emit(word, start)
    }
  }

  function radius(value, offset, owner, utility, controlProperty) {
    const at = positionAt(offset)
    const parts = split(value, /[\s/]/)
    if (controlProperty && parts.length) {
      // A literal 8px still overrides custom themes. Zero can join adjacent controls.
      const lengths = parts.map(part => normalizeRadius(part.value))
      const flat = controlProperty === "border-radius" && lengths.every(length => length === "0")
      if (flat || lengths.some(length => fixedLength.test(length))) {
        finding("control-radius", utility ?? value.trim(), at(utility ? 0 : parts[0].start), owner)
      }
    }
    for (const part of parts) {
      const normalized = normalizeRadius(part.value)
      if (radii.has(normalized) || allowed.has(normalized.toLowerCase())) continue
      const variable = normalized.match(/^var\(\s*(--[\w-]+)\s*\)$/)
      if (variable && tokens.cssVariables.has(variable[1])) continue
      const literal = normalized.match(/^-?(?:\d*\.)?\d+([a-z%]*)$/i)
      const differentUnits = literal && [...radii].some(scale => {
        const entry = scale.match(/^-?(?:\d*\.)?\d+([a-z%]+)$/i)
        return entry && entry[1] !== literal[1]
      })
      if (literal && !differentUnits) finding("custom-radius", utility ?? part.value, at(utility ? 0 : part.start), owner)
      else diagnostic(at(part.start), "unresolved-radius", "Radius cannot be compared statically with the surface scale.")
    }
  }

  function declaration(property, value, offset, owner, utility, control = Boolean(controlContext)) {
    if (!property.startsWith("--")) property = property.toLowerCase()
    if (property.startsWith("--")) colorsIn(value, offset, owner, utility, false)
    else if (colorProperty.test(property)) colorsIn(value, offset, owner, utility)
    else if (radiusProperty.test(property)) radius(value, offset, owner, utility, control && property)
    else if (property === "font-size" && (utility || ast
      ? fixedLength.test(value.trim())
      : /^(?:\d*\.)?\d+px$/i.test(value.trim()))) {
      const start = utility ? 0 : value.length - value.trimStart().length
      finding("arbitrary-font-size", utility ?? value.trim(), positionAt(offset)(start), owner)
    }
    else if (layoutProperty.test(property)) {
      if (controlContext === "single" && !utility && (property === "height" || property === "min-height")) {
        const length = value.trim()
        checkControlHeight(fixedLengthPx(length), length, positionAt(offset)(value.length - value.trimStart().length), owner)
      }
      variables(value, offset)
      if (!allowed.has(value.toLowerCase()) && !/^var\(\s*--[\w-]+\s*\)$/.test(value)) finding("layout-value", utility ?? value, positionAt(offset)(0), owner)
    }
  }

  // Class expressions can resolve to declarations outside the consuming JSX element.
  let controlContext = null
  function checkControlHeight(height, value, offset, owner) {
    if (height && !controlHeights.has(height)) finding("control-height", value, offset, owner)
  }
  function classes(value, offsetAt, owner, separators = classWhitespace, skip) {
    const parts = split(value, separators)
    for (const part of parts) {
      if (skip?.(part)) continue
      const raw = part.value
      const offset = offsetAt(part.start)
      const variants = split(raw, /:/)
      const base = variants.at(-1)?.value.replace(/^!|!$/g, "") ?? ""
      const control = Boolean(controlContext) && variants.slice(0, -1).every(targetsControlRoot)
      onUtility?.(base, location(offset).line, control, parts, raw.slice(0, variants.at(-1)?.start ?? 0))
      if (control && controlContext === "single") checkControlHeight(utilityHeightPx(base), raw, offset, owner)
      if (layoutUtility.test(base)) {
        const value = base.slice(base.indexOf("[") + 1, base.lastIndexOf("]")).replace(/_/g, " ")
        variables(value, () => offset)
        if (!/^var\(\s*--[\w-]+\s*\)$/.test(value)) finding("layout-value", raw, offset, owner)
        continue
      }
      if (/^rounded(?:-[trblse]{1,2})?-\[/.test(base)) {
        radius(base.slice(base.indexOf("[") + 1, base.lastIndexOf("]")).replace(/_/g, " "), offset, owner, raw)
        continue
      }
      if (/^rounded(?:-|$)/.test(base)) {
        const canonical = base.replace(/^rounded-(?:tl|tr|bl|br|ss|se|es|ee|t|r|b|l|s|e)(?=-|$)/, "rounded")
        if (!tokens.radiusClasses.has(canonical)) diagnostic(offset, "unresolved-radius-class", "Radius utility is not in the surface scale.")
        continue
      }
      if (base.startsWith("[") && base.endsWith("]")) {
        const body = base.slice(1, -1)
        const colon = body.indexOf(":")
        if (colon > 0) declaration(body.slice(0, colon), body.slice(colon + 1).replace(/_/g, " "), offset, owner, raw, control)
        continue
      }
      const match = base.match(colorUtility)
      if (!match) continue
      const color = split(match[2], /\//)[0]?.value ?? ""
      if (match[1] === "text" && fixedLength.test(color.match(/^\[(?:length:)?(.+)\]$/)?.[1] ?? "")) {
        finding("arbitrary-font-size", raw, offset, owner)
        continue
      }
      const semanticColors = match[1] === "text" ? tokens.semanticTextColors ?? tokens.semanticColors : tokens.semanticColors
      if (semanticColors.has(color)) continue
      const paletteColor = color === "black" || color === "white" || /^([a-z]+)-(\d{2,3})$/.test(color) && Object.hasOwn(colors, color.replace(/-\d+$/, ""))
      if (tokens.declaredColorNames && !tokens.declaredColorNames.has(color) && otherColorNames.has(color) &&
        !tokens.nonColorUtilityNames?.has(`${match[1]}-${color}`) && !paletteColor &&
        !defaultUtilityNames.has(color) && !/^(inherit|current|transparent)$/.test(color)) {
        diagnostic(offset, "cross-surface-color-class", `Color token ${color} in ${raw} belongs to another app theme and is missing from this surface.`)
        continue
      }
      if (allowed.has(color.toLowerCase())) continue
      if (/^\[.*\]$/.test(color)) {
        let body = color.slice(1, -1).replace(/_/g, " ")
        const hint = body.match(/^([\w-]+):/)
        if (hint && hint[1] !== "color" && hint[1] !== "image") continue
        if (hint) body = body.slice(hint[0].length)
        colorsIn(body, offset, owner, raw)
      } else if (paletteColor) {
        finding("palette-color", raw, offset, owner)
      }
    }
  }

  if (path.endsWith(".html")) {
    // JSDOM parses markup without executing scripts or loading external resources.
    const dom = new JSDOM(source, { includeNodeLocations: true })
    for (const element of dom.window.document.querySelectorAll("[class]")) {
      const attr = dom.nodeLocation(element)?.attrs?.class
      if (!attr) continue
      const value = element.getAttribute("class")
      const index = source.slice(attr.startOffset, attr.endOffset).indexOf(value)
      controlContext = nativeControlKind(element.localName, element.getAttribute("type") ?? "text")
      classes(value, i => index < 0 ? attr.startOffset : attr.startOffset + index + i, element.localName)
    }
    dom.window.close()
  } else if (!ast) {
    try {
      const root = postcss.parse(source, { from: path })
      const cssOwner = node => {
        for (let parent = node.parent; parent; parent = parent.parent) if (parent.type === "rule") return parent.selector
        return null
      }
      root.walkDecls(node => {
        const start = node.source.start.offset + node.prop.length + node.raws.between.length
        declaration(node.prop, maskCssComments(node.raws.value?.raw ?? node.value), start, cssOwner(node))
      })
      root.walkAtRules("apply", node => {
        const start = node.source.start.offset + 1 + node.name.length + (node.raws.afterName?.length ?? 0)
        classes(maskCssComments(node.raws.params?.raw ?? node.params), index => start + index, cssOwner(node))
      })
    } catch (error) {
      result.diagnostics.push({ path, code: "parse-error", message: error.reason ?? "CSS parse failed.", severity: "error", line: error.line ?? 1, column: error.column ?? 1 })
    }
  } else {
    for (const error of ast.parseDiagnostics) diagnostic(error.start ?? 0, "parse-error", ts.flattenDiagnosticMessageText(error.messageText, " "), "error")
    if (ast.parseDiagnostics.length) return result
    const mutated = new Set()

    function owner(node) {
      for (let parent = node.parent; parent; parent = parent.parent) {
        if ((ts.isFunctionLike(parent) || ts.isClassDeclaration(parent) || ts.isVariableDeclaration(parent) || ts.isPropertyAssignment(parent) && ts.isFunctionLike(unwrap(parent.initializer))) && parent.name && !ts.isComputedPropertyName(parent.name)) return parent.name.text ?? null
      }
      return null
    }
    function unwrap(node) {
      while (node && (ts.isParenthesizedExpression(node) || ts.isAsExpression(node) || ts.isTypeAssertionExpression(node) || ts.isSatisfiesExpression(node) || ts.isNonNullExpression(node))) node = node.expression
      return node
    }
    function constInitializer(decl) {
      return ts.isIdentifier(decl.name) && (decl.parent.flags & ts.NodeFlags.Const) ? decl.initializer : null
    }
    // Lexical lookup avoids confusing an API field with a class map or a shadowed prop.
    function lookup(identifier, fallback = null) {
      const name = identifier.text
      for (let scope = identifier.parent; scope; scope = scope.parent) {
        if (ts.isFunctionLike(scope) && scope.parameters.some(param => boundName(param.name, name))) return null
        if (ts.isForStatement(scope) || ts.isForOfStatement(scope) || ts.isForInStatement(scope)) {
          const initializer = scope.initializer
          if (initializer && ts.isVariableDeclarationList(initializer)) {
            const decl = initializer.declarations.find(decl => boundName(decl.name, name))
            if (decl) return constInitializer(decl)
          }
        }
        const statements = ts.isSourceFile(scope) || ts.isBlock(scope) ? scope.statements : null
        if (!statements) continue
        for (const statement of statements) {
          if ((ts.isFunctionDeclaration(statement) || ts.isClassDeclaration(statement)) && statement.name?.text === name) return null
          if (!ts.isVariableStatement(statement)) continue
          for (const decl of statement.declarationList.declarations) {
            if (boundName(decl.name, name)) return constInitializer(decl)
          }
        }
      }
      return fallback
    }
    function boundName(node, name) {
      return ts.isIdentifier(node) ? node.text === name : node.elements.some(item => !ts.isOmittedExpression(item) && boundName(item.name, name))
    }
    function resolve(node, visited) {
      node = unwrap(node)
      if (!node || visited.has(node)) return null
      if (ts.isIdentifier(node)) {
        const next = lookup(node, false)
        if (next === false) return node.text === "undefined" ? node : null
        if (!next || mutated.has(unwrap(next))) return null
        return resolve(next, new Set([...visited, node]))
      }
      if (ts.isPropertyAccessExpression(node) || ts.isElementAccessExpression(node)) {
        const object = resolve(node.expression, new Set([...visited, node]))
        const key = ts.isPropertyAccessExpression(node) ? node.name.text : node.argumentExpression && (ts.isStringLiteralLike(node.argumentExpression) || ts.isNumericLiteral(node.argumentExpression)) ? node.argumentExpression.text : null
        if (!object || !ts.isObjectLiteralExpression(object) || key === null) return null
        for (const property of [...object.properties].reverse()) {
          if (ts.isSpreadAssignment(property) || property.name && ts.isComputedPropertyName(property.name)) return null
          if (property.name?.text === key) return ts.isPropertyAssignment(property) ? resolve(property.initializer, new Set([...visited, node])) : null
        }
        return null
      }
      return node
    }
    function collectMutations(node) {
      let target = ts.isBinaryExpression(node) && node.operatorToken.kind >= ts.SyntaxKind.FirstAssignment && node.operatorToken.kind <= ts.SyntaxKind.LastAssignment ? node.left : ts.isDeleteExpression(node) ? node.expression : (ts.isPrefixUnaryExpression(node) || ts.isPostfixUnaryExpression(node)) && [ts.SyntaxKind.PlusPlusToken, ts.SyntaxKind.MinusMinusToken].includes(node.operator) ? node.operand : null
      while (target && (ts.isPropertyAccessExpression(target) || ts.isElementAccessExpression(target))) target = target.expression
      if (target && ts.isIdentifier(target)) {
        const resolved = resolve(target, new Set())
        if (resolved) mutated.add(resolved)
      }
      ts.forEachChild(node, collectMutations)
    }
    collectMutations(ast)

    // Map cooked string indices back through escapes or entities to the original source.
    function stringContent(node) {
      const start = node.getStart(ast)
      const raw = source.slice(start + 1, node.end - (ts.isTemplateHead(node) || ts.isTemplateMiddle(node) ? 2 : 1))
      const quotedJsx = ts.isJsxAttribute(node.parent)
      let value = ""
      const offsets = []
      for (let i = 0; i < raw.length; i++) {
        const original = i
        let decoded = raw[i]
        if (quotedJsx && raw[i] === "&") {
          const entity = raw.slice(i).match(/^&(?:#(\d+)|#x([\da-f]+)|([a-z][\da-z]*));/i)
          if (entity) {
            if (entity[3]) {
              decoded = decodeJsxName(entity[0])
            } else {
              const codePoint = entity[1] ? parseInt(entity[1], 10) : parseInt(entity[2], 16)
              decoded = codePoint <= 0x10ffff ? String.fromCodePoint(codePoint) : entity[0]
            }
            if (decoded !== entity[0]) i += entity[0].length - 1
            else decoded = raw[i]
          }
        } else if (!quotedJsx && raw[i] === "\\") {
          const escape = raw[++i]
          if (escape === "\n") continue
          if (escape === "\r") { if (raw[i + 1] === "\n") i++; continue }
          const unicode = escape === "u" ? raw.slice(i + 1).match(/^\{([\da-f]+)\}|^([\da-f]{4})/i) : null
          const hex = escape === "x" ? raw.slice(i + 1).match(/^[\da-f]{2}/i) : null
          if (unicode) { decoded = String.fromCodePoint(parseInt(unicode[1] ?? unicode[2], 16)); i += unicode[0].length }
          else if (hex) { decoded = String.fromCharCode(parseInt(hex[0], 16)); i += 2 }
          else decoded = ({n: "\n", r: "\r", t: "\t", b: "\b", f: "\f", v: "\v", 0: "\0"})[escape] ?? escape
        }
        value += decoded
        for (let j = 0; j < decoded.length; j++) offsets.push(start + 1 + original)
      }
      return { value, offsetAt: index => offsets[index] ?? node.end - 1 }
    }

    function unresolved(node, context) {
      diagnostic(node.getStart(ast), "dynamic-styling", `Unresolved ${context} expression; runtime styling is outside static coverage.`)
    }
    const jsxPropertyMembers = new Set()

    function effectiveProperties(node, visited, context = "class map") {
      const object = resolve(node, visited)
      const properties = new Map()
      let unknown = false
      if (!object || !ts.isObjectLiteralExpression(object)) {
        unresolved(node, context + " spread")
        return { properties, unknown: true }
      }
      const nextVisited = new Set([...visited, object])
      for (const prop of object.properties) {
        if (ts.isSpreadAssignment(prop)) {
          const spread = effectiveProperties(prop.expression, nextVisited, context)
          // An unknown spread may replace any earlier key, including through nested spreads.
          if (spread.unknown) { properties.clear(); unknown = true }
          for (const [key, value] of spread.properties) properties.set(key, value)
        } else {
          const computed = ts.isComputedPropertyName(prop.name)
          const key = computed ? unwrap(prop.name.expression) : prop.name
          const name = !computed || ts.isStringLiteralLike(key) || ts.isNumericLiteral(key) ? key.text : undefined
          if (name === undefined) {
            unresolved(prop.name, context + " key")
            properties.clear()
            unknown = true
          } else {
            if (context === "JSX prop" && isJsxStylingProp(name)) jsxPropertyMembers.add(prop)
            properties.set(name, prop)
          }
        }
      }
      return { properties, unknown }
    }
    function staticallyFalsy(node, visited) {
      const value = resolve(node, visited)
      if (!value) return false
      if (ts.isStringLiteralLike(value)) return value.text === ""
      if (ts.isNumericLiteral(value)) return Number(value.text) === 0
      if (ts.isBigIntLiteral(value)) return Number(value.text.slice(0, -1)) === 0
      if (ts.isPrefixUnaryExpression(value) && (value.operator === ts.SyntaxKind.MinusToken || value.operator === ts.SyntaxKind.PlusToken) && (ts.isNumericLiteral(value.operand) || ts.isBigIntLiteral(value.operand))) return staticallyFalsy(value.operand, visited)
      if (ts.isIdentifier(value) && value.text === "undefined") return true
      return value.kind === ts.SyntaxKind.FalseKeyword || value.kind === ts.SyntaxKind.NullKeyword || ts.isVoidExpression(value)
    }

    function isAddition(node) {
      return ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.PlusToken
    }

    // Expand runtime selections only at class use sites. A later .title, for
    // example, must still filter out sibling labels in every size variant.
    function* classAlternatives(node, visited) {
      node = unwrap(node)
      if (!node || visited.has(node) || mutated.has(node)) return
      const next = new Set([...visited, node])
      if (ts.isIdentifier(node)) {
        yield* classAlternatives(lookup(node), next)
      } else if (ts.isPropertyAccessExpression(node) || ts.isElementAccessExpression(node)) {
        const key = ts.isPropertyAccessExpression(node) ? node.name : resolve(node.argumentExpression, next)
        const name = key && (ts.isPropertyAccessExpression(node) || ts.isStringLiteralLike(key) || ts.isNumericLiteral(key)) ? key.text : null
        for (const object of classAlternatives(node.expression, next)) {
          if (!ts.isObjectLiteralExpression(object)) continue
          for (const [field, prop] of effectiveProperties(object, next).properties) {
            if (name !== null && field !== name) continue
            if (ts.isPropertyAssignment(prop)) yield* classAlternatives(prop.initializer, next)
            else if (ts.isShorthandPropertyAssignment(prop)) yield* classAlternatives(prop.name, next)
          }
        }
      } else {
        yield node
      }
    }

    function classExpression(node, visited = new Set(), mode = "classes", separators = classWhitespace) {
      node = unwrap(node)
      if (!node) return
      if (visited.has(node)) { unresolved(node, "class"); return }
      const nextVisited = new Set([...visited, node])
      if (ts.isStringLiteralLike(node)) {
        const text = stringContent(node)
        classes(text.value, text.offsetAt, owner(node), separators)
      } else if (ts.isIdentifier(node) || ts.isPropertyAccessExpression(node) || ts.isElementAccessExpression(node)) {
        if (ts.isIdentifier(node) && node.text === "undefined") return
        const resolved = resolve(node, visited)
        if (resolved && resolved !== node) classExpression(resolved, nextVisited, mode, separators)
        else {
          unresolved(node, "class")
          for (const value of new Set(classAlternatives(node, visited))) {
            classExpression(value, nextVisited, mode, separators)
          }
        }
      } else if (ts.isCallExpression(node)) {
        const name = ts.isIdentifier(node.expression) ? node.expression.text : ""
        if (compositions.has(name)) {
          if (name === "cva") {
            if (node.arguments[0]) classExpression(node.arguments[0], nextVisited, "classes", separators)
            if (node.arguments[1]) classExpression(node.arguments[1], nextVisited, "options", separators)
          } else {
            // cn can normalize non-ASCII whitespace via tailwind-merge.
            const whitespace = name === "cn" ? /\s/ : separators
            for (const arg of node.arguments) classExpression(arg, nextVisited, "classes", whitespace)
          }
        } else {
          const factory = ts.isIdentifier(node.expression) && resolve(node.expression, visited)
          if (factory && ts.isCallExpression(factory) && ts.isIdentifier(factory.expression) && factory.expression.text === "cva") classExpression(factory, nextVisited, "classes", separators)
          else unresolved(node, "class")
        }
      } else if (ts.isConditionalExpression(node)) {
        classExpression(node.whenTrue, nextVisited, mode, separators)
        classExpression(node.whenFalse, nextVisited, mode, separators)
      } else if (ts.isBinaryExpression(node) && [ts.SyntaxKind.AmpersandAmpersandToken, ts.SyntaxKind.BarBarToken, ts.SyntaxKind.QuestionQuestionToken].includes(node.operatorToken.kind)) {
        if (node.operatorToken.kind !== ts.SyntaxKind.AmpersandAmpersandToken) classExpression(node.left, nextVisited, mode, separators)
        classExpression(node.right, nextVisited, mode, separators)
      } else if (ts.isArrayLiteralExpression(node)) {
        for (const element of node.elements) classExpression(element, nextVisited, mode, separators)
      } else if (ts.isObjectLiteralExpression(node)) {
        for (const [name, prop] of effectiveProperties(node, visited).properties) {
          if (!ts.isPropertyAssignment(prop) && !ts.isShorthandPropertyAssignment(prop)) { unresolved(prop, "class map"); continue }
          const value = ts.isPropertyAssignment(prop) ? prop.initializer : prop.name
          // Ant Design classNames maps semantic slots to classes, unlike a cn() condition map.
          if (mode === "slots") classExpression(value, nextVisited, "slots", separators)
          else if (mode === "options") {
            if (name === "variants") classExpression(value, nextVisited, "variants", separators)
            else if (name === "compoundVariants") classExpression(value, nextVisited, "compound", separators)
          } else if (mode === "variants") classExpression(value, nextVisited, "variant-values", separators)
          else if (mode === "variant-values") classExpression(value, nextVisited, "classes", separators)
          else if (mode === "compound") {
            if (name === "class" || name === "className") classExpression(value, nextVisited, "classes", separators)
          } else if (!staticallyFalsy(value, nextVisited)) {
            const key = ts.isComputedPropertyName(prop.name) ? unwrap(prop.name.expression) : prop.name
            if (ts.isStringLiteralLike(key)) classExpression(key, nextVisited, "classes", separators)
            else classes(name, i => key.getStart(ast) + i, owner(key), separators)
          }
        }
      } else if (ts.isTemplateExpression(node) || isAddition(node)) {
        // Split only after reassembling static text. Dynamic holes can be
        // checked independently only when they occupy a whole class token.
        const holes = new Map()
        const offsets = []
        let value = ""
        function appendText(fragment) {
          const text = stringContent(fragment)
          value += text.value
          for (let j = 0; j < text.value.length; j++) offsets.push(text.offsetAt(j))
        }
        function appendHole(expression) {
          holes.set(value.length, expression)
          value += "\0"
          offsets.push(expression.getStart(ast))
        }
        function append(part) {
          part = unwrap(part)
          if (isAddition(part)) {
            append(part.left)
            append(part.right)
          } else if (ts.isTemplateExpression(part)) {
            appendText(part.head)
            for (const span of part.templateSpans) {
              appendHole(span.expression)
              appendText(span.literal)
            }
          } else if (ts.isStringLiteralLike(part)) appendText(part)
          else appendHole(part)
        }
        append(node)
        let standalone = 0
        classes(value, index => offsets[index], owner(node), separators, part => {
          for (let i = part.value.indexOf("\0"); i !== -1; i = part.value.indexOf("\0", i + 1)) {
            const expression = holes.get(part.start + i)
            if (!expression) continue
            if (part.value.length === 1) {
              standalone++
              classExpression(expression, nextVisited, mode, separators)
            }
            return true
          }
          return false
        })
        if (standalone !== holes.size) unresolved(node, "class expression")
      } else if (![ts.SyntaxKind.FalseKeyword, ts.SyntaxKind.TrueKeyword, ts.SyntaxKind.NullKeyword, ts.SyntaxKind.NumericLiteral].includes(node.kind)) unresolved(node, "class")
    }

    function styleValue(node, property, visited) {
      const value = resolve(node, visited)
      if (value && ts.isConditionalExpression(value)) {
        const next = new Set([...visited, value])
        styleValue(value.whenTrue, property, next)
        styleValue(value.whenFalse, property, next)
      } else if (value && ts.isStringLiteralLike(value)) {
        const text = stringContent(value)
        declaration(property, text.value, text.offsetAt, owner(value))
      } else if (value && (ts.isNumericLiteral(value) || ts.isPrefixUnaryExpression(value) && ts.isNumericLiteral(value.operand))) {
        const number = value.getText(ast)
        declaration(property, property === "z-index" || Number(number) === 0 ? number : `${number}px`, value.getStart(ast), owner(value))
      } else unresolved(node, "style value")
    }

    function styleExpression(node, visited = new Set(), later = new Set()) {
      node = unwrap(node)
      if (!node) return null
      const resolved = resolve(node, visited)
      if (!resolved || visited.has(resolved)) { unresolved(node, "style"); return null }
      const nextVisited = new Set([...visited, resolved])
      if (ts.isConditionalExpression(resolved)) {
        const whenTrue = styleExpression(resolved.whenTrue, nextVisited, later)
        const whenFalse = styleExpression(resolved.whenFalse, nextVisited, later)
        // Earlier values survive a conditional spread unless both paths replace the key.
        return whenTrue && whenFalse ? new Set([...whenTrue].filter(key => whenFalse.has(key))) : null
      }
      if (!ts.isObjectLiteralExpression(resolved)) { unresolved(resolved, "style"); return null }
      let overwritten = new Set(later)
      for (const prop of [...resolved.properties].reverse()) {
        if (ts.isSpreadAssignment(prop)) {
          overwritten = styleExpression(prop.expression, nextVisited, overwritten)
          if (!overwritten) return null
          continue
        }
        const name = prop.name.text
        if (name === undefined) { unresolved(prop, "style key"); return null }
        if (overwritten.has(name)) continue
        overwritten.add(name)
        if (!ts.isPropertyAssignment(prop) && !ts.isShorthandPropertyAssignment(prop)) { unresolved(prop, "style property"); continue }
        const property = name.startsWith("--") ? name : kebab(name)
        if (property !== "font-size" && !property.startsWith("--") && !colorProperty.test(property) && !radiusProperty.test(property) && !layoutProperty.test(property)) continue
        styleValue(ts.isShorthandPropertyAssignment(prop) ? prop.name : prop.initializer, property, nextVisited)
      }
      return overwritten
    }
    function inputType(prop) {
      if (!prop) return undefined
      const value = ts.isShorthandPropertyAssignment(prop) ? prop.name : prop.initializer
      const resolved = value && resolve(ts.isJsxExpression(value) ? value.expression : value, new Set())
      return resolved && ts.isStringLiteralLike(resolved) ? resolved.text : undefined
    }
    // Map each local import to its allowed member paths. An empty path means
    // the binding itself is a control.
    const controlImports = new Map()
    for (const statement of ast.statements) {
      if (!ts.isImportDeclaration(statement)) continue
      const clause = statement.importClause
      if (!clause || clause.isTypeOnly) continue
      const source = statement.moduleSpecifier.text
      const target = source.startsWith(".") ? posix.join(posix.dirname(path), source) : source
      const shared = /^(?:@|apps\/packages\/ui\/src)\/components\/Common\/(IconButton|Button)$/.exec(target)?.[1]
      const controls = controlsByModule.get(source)
      if ((shared || source === "next/link") && clause.name) controlImports.set(clause.name.text, new Set([""]))
      const bindings = clause.namedBindings
      if (!bindings || (!shared && !controls)) continue
      if (ts.isNamespaceImport(bindings)) {
        if (controls) controlImports.set(bindings.name.text, controls)
        continue
      }
      for (const specifier of bindings.elements) {
        if (specifier.isTypeOnly) continue
        const name = (specifier.propertyName ?? specifier.name).text
        const members = new Set()
        if (name === shared || controls?.has(name)) members.add("")
        for (const control of controls ?? []) {
          if (control.startsWith(name + ".")) members.add(control.slice(name.length + 1))
        }
        if (members.size) controlImports.set(specifier.name.text, members)
      }
    }
    function importedControl(tag) {
      const members = []
      while (ts.isPropertyAccessExpression(tag)) {
        members.unshift(tag.name.text)
        tag = tag.expression
      }
      if (!ts.isIdentifier(tag) || !controlImports.get(tag.text)?.has(members.join(".")) ||
          lookup(tag, false) !== false) return null
      return members.at(-1) === "TextArea" ? "multiline" : "single"
    }
    function jsxAttributes(node) {
      const tag = node.parent.tagName.getText(ast)
      let type = "text"
      const properties = new Map()
      for (const prop of node.properties) {
        if (ts.isJsxSpreadAttribute(prop)) {
          const spread = effectiveProperties(prop.expression, new Set(), "JSX prop")
          if (spread.unknown) {
            properties.clear()
            type = undefined
          }
          if (tag === "input" && spread.properties.has("type")) type = inputType(spread.properties.get("type"))
          for (const [name, member] of spread.properties) {
            if (isJsxStylingProp(name)) properties.set(name, member)
          }
        } else {
          const name = prop.name.getText(ast)
          if (tag === "input" && name === "type") type = inputType(prop)
          if (isJsxStylingProp(name)) properties.set(name, prop)
        }
      }
      for (const [name, prop] of properties) {
        let value
        if (ts.isJsxAttribute(prop)) {
          value = prop.initializer
          if (value && ts.isJsxExpression(value)) value = value.expression
          else if (value && name === "style") { unresolved(value, "style"); continue }
        } else if (ts.isPropertyAssignment(prop)) value = prop.initializer
        else if (ts.isShorthandPropertyAssignment(prop)) value = prop.name
        else { unresolved(prop, "JSX prop"); continue }
        controlContext = name === "style" || name === "className" || name === "class"
          ? nativeControlKind(tag, type) || importedControl(node.parent.tagName)
          : null
        if (name === "style") styleExpression(value)
        else if (name === "classNames") classExpression(value, new Set(), "slots")
        else classExpression(value)
        controlContext = null
      }
    }
    const compositionCalls = []
    function visit(node) {
      if (ts.isJsxAttributes(node)) jsxAttributes(node)
      else if (ts.isCallExpression(node) && ts.isIdentifier(node.expression) && compositions.has(node.expression.text)) compositionCalls.push(node)
      ts.forEachChild(node, visit)
    }
    visit(ast)
    for (const call of compositionCalls) {
      // Calls in JSX styling props are analyzed only if the prop survives overwrite resolution.
      let parent = call.parent
      for (; parent; parent = parent.parent) {
        if (jsxPropertyMembers.has(parent) || ts.isJsxSpreadAttribute(parent) ||
          ts.isJsxAttribute(parent) && isJsxStylingProp(parent.name.getText(ast))) break
      }
      if (!parent) classExpression(call)
    }
  }
  const compare = (a, b) => a.line - b.line || a.column - b.column || (a.rule < b.rule ? -1 : a.rule > b.rule ? 1 : 0)
  result.findings.sort(compare)
  result.diagnostics.sort((a, b) => (a.line ?? 0) - (b.line ?? 0) || (a.column ?? 0) - (b.column ?? 0) || (a.code < b.code ? -1 : a.code > b.code ? 1 : 0))
  return result
}
