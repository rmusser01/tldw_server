/**
 * Revision-anchored quote fingerprinting and re-anchoring utility mirroring
 * `tldw_Server_API/app/core/Writing/manuscript_annotations.py` (ADR-098 / R06).
 */

export const CONTEXT_WINDOW_CHARS = 240

export type AnchorMatchStatus = "attached" | "reattached" | "needs_review"

export interface SelectionAnchor {
  quote: string
  prefix: string
  suffix: string
  startOffset: number
  endOffset: number
  sha256: string
}

export interface ReanchorResult {
  status: AnchorMatchStatus
  startOffset: number | null
  endOffset: number | null
}

/**
 * Synchronous deterministic SHA-256 (FIPS 180-4) over UTF-8 text so anchor
 * fingerprints work cleanly in both browsers and jsdom tests without async races.
 */
const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
  0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
  0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
  0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
  0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
  0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
  0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
  0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
  0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
])

const rotr = (value: number, bits: number): number =>
  (value >>> bits) | (value << (32 - bits))

export function sha256HexSync(input: string): string {
  const bytes = new TextEncoder().encode(input)
  const bitLen = bytes.length * 8
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64
  const padded = new Uint8Array(paddedLen)
  padded.set(bytes)
  padded[bytes.length] = 0x80
  const view = new DataView(padded.buffer)
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false)
  view.setUint32(paddedLen - 4, bitLen >>> 0, false)

  let h0 = 0x6a09e667
  let h1 = 0xbb67ae85
  let h2 = 0x3c6ef372
  let h3 = 0xa54ff53a
  let h4 = 0x510e527f
  let h5 = 0x9b05688c
  let h6 = 0x1f83d9ab
  let h7 = 0x5be0cd19

  const w = new Uint32Array(64)
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = view.getUint32(offset + i * 4, false)
    }
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3)
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10)
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0
    }
    let a = h0
    let b = h1
    let c = h2
    let d = h3
    let e = h4
    let f = h5
    let g = h6
    let h = h7

    for (let i = 0; i < 64; i++) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
      const ch = (e & f) ^ (~e & g)
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
      const maj = (a & b) ^ (a & c) ^ (b & c)
      const temp2 = (S0 + maj) >>> 0
      h = g
      g = f
      f = e
      e = (d + temp1) >>> 0
      d = c
      c = b
      b = a
      a = (temp1 + temp2) >>> 0
    }

    h0 = (h0 + a) >>> 0
    h1 = (h1 + b) >>> 0
    h2 = (h2 + c) >>> 0
    h3 = (h3 + d) >>> 0
    h4 = (h4 + e) >>> 0
    h5 = (h5 + f) >>> 0
    h6 = (h6 + g) >>> 0
    h7 = (h7 + h) >>> 0
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((word) => word.toString(16).padStart(8, "0"))
    .join("")
}

export function captureSelectionAnchor(
  fullText: string,
  selectedQuote: string,
  explicitStartOffset?: number
): SelectionAnchor {
  const quote = selectedQuote.trim()
  let startOffset =
    typeof explicitStartOffset === "number" &&
    explicitStartOffset >= 0 &&
    fullText.slice(explicitStartOffset, explicitStartOffset + quote.length) === quote
      ? explicitStartOffset
      : fullText.indexOf(quote)
  if (startOffset < 0) {
    startOffset = 0
  }
  const endOffset = startOffset + quote.length
  const prefix = fullText.slice(
    Math.max(0, startOffset - CONTEXT_WINDOW_CHARS),
    startOffset
  )
  const suffix = fullText.slice(endOffset, endOffset + CONTEXT_WINDOW_CHARS)
  const sha256 = sha256HexSync(`${prefix}\u0000${quote}\u0000${suffix}`)

  return {
    quote,
    prefix,
    suffix,
    startOffset,
    endOffset,
    sha256
  }
}

function scoreContextMatch(
  text: string,
  startOffset: number,
  quoteLength: number,
  prefix: string,
  suffix: string
): number {
  let score = 0
  if (prefix) {
    const candidatePrefix = text.slice(
      Math.max(0, startOffset - prefix.length),
      startOffset
    )
    const maxLen = Math.min(prefix.length, candidatePrefix.length)
    let matchedTail = 0
    while (
      matchedTail < maxLen &&
      prefix[prefix.length - 1 - matchedTail] ===
        candidatePrefix[candidatePrefix.length - 1 - matchedTail]
    ) {
      matchedTail++
    }
    score += matchedTail
  }
  if (suffix) {
    const endOffset = startOffset + quoteLength
    const candidateSuffix = text.slice(endOffset, endOffset + suffix.length)
    const maxLen = Math.min(suffix.length, candidateSuffix.length)
    let matchedHead = 0
    while (
      matchedHead < maxLen &&
      suffix[matchedHead] === candidateSuffix[matchedHead]
    ) {
      matchedHead++
    }
    score += matchedHead
  }
  return score
}

export function reanchorSelection(
  currentText: string,
  anchor: Pick<SelectionAnchor, "quote" | "prefix" | "suffix" | "startOffset" | "endOffset">
): ReanchorResult {
  const quote = anchor.quote
  if (!quote || !currentText) {
    return { status: "needs_review", startOffset: null, endOffset: null }
  }

  // 1. Exact offset match -> attached
  if (
    anchor.startOffset >= 0 &&
    currentText.slice(anchor.startOffset, anchor.startOffset + quote.length) === quote
  ) {
    return {
      status: "attached",
      startOffset: anchor.startOffset,
      endOffset: anchor.startOffset + quote.length
    }
  }

  // 2. Scan all exact quote occurrences and disambiguate via 240-char prefix/suffix
  const positions: number[] = []
  let searchFrom = 0
  while (searchFrom <= currentText.length - quote.length) {
    const found = currentText.indexOf(quote, searchFrom)
    if (found < 0) break
    positions.push(found)
    searchFrom = found + 1
  }

  if (positions.length === 0) {
    return { status: "needs_review", startOffset: null, endOffset: null }
  }

  if (positions.length === 1) {
    return {
      status: "reattached",
      startOffset: positions[0],
      endOffset: positions[0] + quote.length
    }
  }

  let bestPos = positions[0]
  let bestScore = -1
  let tie = false
  for (const pos of positions) {
    const score = scoreContextMatch(
      currentText,
      pos,
      quote.length,
      anchor.prefix,
      anchor.suffix
    )
    if (score > bestScore) {
      bestScore = score
      bestPos = pos
      tie = false
    } else if (score === bestScore) {
      tie = true
    }
  }

  if (bestScore <= 0 || tie) {
    return { status: "needs_review", startOffset: null, endOffset: null }
  }

  return {
    status: "reattached",
    startOffset: bestPos,
    endOffset: bestPos + quote.length
  }
}
