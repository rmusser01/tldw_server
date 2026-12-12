export const MAX_SECTION_SOURCE_BYTES = 64 * 1024 * 1024

export type SectionWavMetadata = {
  frames: number
  sample_rate_hz: number
  channels: 1 | 2
  sample_width_bytes: 2 | 3
  byte_length: number
}

const fourCC = (tag: string) => new DataView(new TextEncoder().encode(tag).buffer).getUint32(0)
const RIFF = fourCC("RIFF")
const WAVE = fourCC("WAVE")
const FORMAT = fourCC("fmt ")
const DATA = fourCC("data")
const PCM_SUBFORMAT = [1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]

type PcmFormat = Pick<SectionWavMetadata, "channels" | "sample_rate_hz" | "sample_width_bytes">

const readPcmFormat = (view: DataView, offset: number, size: number): PcmFormat => {
  if (size < 16 || size === 17) throw new Error("Incomplete WAV format")
  const tag = view.getUint16(offset, true)
  const channels = view.getUint16(offset + 2, true)
  const rate = view.getUint32(offset + 4, true)
  const byteRate = view.getUint32(offset + 8, true)
  const alignment = view.getUint16(offset + 12, true)
  const bits = view.getUint16(offset + 14, true)

  if (tag === 0xfffe) {
    if (size < 40 || !PCM_SUBFORMAT.every((byte, index) => view.getUint8(offset + 24 + index) === byte)) {
      throw new Error("Expected an extensible PCM WAV format")
    }
    const extensionSize = view.getUint16(offset + 16, true)
    const validBits = view.getUint16(offset + 18, true)
    if (extensionSize < 22 || extensionSize > size - 18 || validBits === 0 || validBits > bits) {
      throw new Error("Invalid extensible PCM WAV format")
    }
  } else if (tag !== 1) {
    throw new Error("Expected integer PCM WAV samples")
  }

  if ((channels !== 1 && channels !== 2) || (bits !== 16 && bits !== 24) || rate === 0) {
    throw new Error("Expected mono or stereo 16- or 24-bit PCM WAV audio")
  }
  const width = bits === 16 ? 2 : 3
  if (alignment !== channels * width || byteRate !== alignment * rate) {
    throw new Error("Inconsistent WAV frame alignment or byte rate")
  }
  return { channels, sample_rate_hz: rate, sample_width_bytes: width }
}

/** Inspect a complete RIFF PCM WAV before passing it to a decoder or staging it. */
export function inspectSectionWav(wav: ArrayBuffer): SectionWavMetadata {
  const byteLength = wav.byteLength
  if (byteLength > MAX_SECTION_SOURCE_BYTES) throw new RangeError("WAV exceeds 64 MiB")
  const view = new DataView(wav)
  if (byteLength < 12 || view.getUint32(0) !== RIFF || view.getUint32(8) !== WAVE) {
    throw new Error("Expected a RIFF WAV file")
  }
  if (view.getUint32(4, true) + 8 !== byteLength) throw new Error("RIFF length differs from WAV file length")

  let format: PcmFormat | undefined
  let frames: number | undefined
  for (let offset = 12; offset < byteLength;) {
    if (byteLength - offset < 8) throw new Error("Incomplete RIFF chunk header")
    const tag = view.getUint32(offset)
    const size = view.getUint32(offset + 4, true)
    const start = offset + 8
    offset = start + size + size % 2
    if (offset > byteLength) throw new Error("RIFF chunk exceeds the WAV file length")

    if (tag === FORMAT) {
      if (format) throw new Error("Duplicate WAV format chunk")
      format = readPcmFormat(view, start, size)
    } else if (tag === DATA) {
      if (!format || frames !== undefined) throw new Error("Expected one WAV data chunk after the format")
      frames = size / (format.channels * format.sample_width_bytes)
      if (frames === 0 || !Number.isInteger(frames)) throw new Error("Expected complete PCM WAV frames")
    }
  }
  if (!format || frames === undefined) throw new Error("Missing WAV format or audio data")
  return { ...format, frames, byte_length: byteLength }
}
