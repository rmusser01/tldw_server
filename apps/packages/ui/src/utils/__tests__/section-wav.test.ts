import { describe, expect, it } from "vitest"
import { inspectSectionWav, MAX_SECTION_SOURCE_BYTES } from "../section-wav"

const writeTag = (view: DataView, offset: number, tag: string) => {
  for (let index = 0; index < 4; index++) view.setUint8(offset + index, tag.charCodeAt(index))
}

const format = (channels: number, bits: number, extensible = false): Uint8Array<ArrayBuffer> => {
  const bytes = new Uint8Array(extensible ? 40 : 16)
  const view = new DataView(bytes.buffer)
  const alignment = channels * bits / 8
  view.setUint16(0, extensible ? 0xfffe : 1, true)
  view.setUint16(2, channels, true)
  view.setUint32(4, 44100, true)
  view.setUint32(8, 44100 * alignment, true)
  view.setUint16(12, alignment, true)
  view.setUint16(14, bits, true)
  if (extensible) {
    view.setUint16(16, 22, true)
    view.setUint16(18, bits, true)
    bytes.set([1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113], 24)
  }
  return bytes
}

const riff = (...chunks: Array<[string, Uint8Array]>): ArrayBuffer => {
  const length = 12 + chunks.reduce((sum, [, bytes]) => sum + 8 + bytes.length + bytes.length % 2, 0)
  const wav = new ArrayBuffer(length)
  const view = new DataView(wav)
  writeTag(view, 0, "RIFF")
  writeTag(view, 8, "WAVE")
  view.setUint32(4, length - 8, true)
  let offset = 12
  for (const [tag, bytes] of chunks) {
    writeTag(view, offset, tag)
    view.setUint32(offset + 4, bytes.length, true)
    new Uint8Array(wav, offset + 8, bytes.length).set(bytes)
    offset += 8 + bytes.length + bytes.length % 2
  }
  return wav
}

describe("inspectSectionWav", () => {
  it("reads stereo PCM metadata without decoding samples", () => {
    const wav = riff(["fmt ", format(2, 16)], ["data", new Uint8Array(20)])
    expect(inspectSectionWav(wav)).toEqual({
      frames: 5,
      channels: 2,
      sample_rate_hz: 44100,
      sample_width_bytes: 2,
      byte_length: wav.byteLength
    })
  })

  it("skips odd padded chunks and accepts 24-bit mono extensible PCM", () => {
    const wav = riff(["JUNK", new Uint8Array(3)], ["fmt ", format(1, 24, true)], ["data", new Uint8Array(9)])
    expect(inspectSectionWav(wav)).toEqual({
      frames: 3,
      channels: 1,
      sample_rate_hz: 44100,
      sample_width_bytes: 3,
      byte_length: wav.byteLength
    })
  })

  it("rejects oversized and truncated files", () => {
    expect(() => inspectSectionWav(new ArrayBuffer(MAX_SECTION_SOURCE_BYTES + 1))).toThrow(/64 MiB/)
    const wav = riff(["fmt ", format(1, 16)], ["data", new Uint8Array(2)])
    expect(() => inspectSectionWav(wav.slice(0, -1))).toThrow(/length/i)
  })

  it("rejects misordered or duplicate chunks and partial frames", () => {
    const fmt: [string, Uint8Array] = ["fmt ", format(2, 16)]
    const data: [string, Uint8Array] = ["data", new Uint8Array(4)]
    expect(() => inspectSectionWav(riff(data, fmt))).toThrow(/data/i)
    expect(() => inspectSectionWav(riff(fmt, fmt, data))).toThrow(/format/i)
    expect(() => inspectSectionWav(riff(fmt, data, data))).toThrow(/data/i)
    expect(() => inspectSectionWav(riff(fmt, ["data", new Uint8Array(5)]))).toThrow(/frames/i)
    expect(() => inspectSectionWav(riff(fmt, ["data", new Uint8Array(0)]))).toThrow(/frames/i)
  })

  it("rejects non-PCM subtypes and inconsistent PCM rates", () => {
    const fmt = format(2, 24, true)
    fmt[24] = 3
    expect(() => inspectSectionWav(riff(["fmt ", fmt], ["data", new Uint8Array(6)]))).toThrow(/PCM/)
    const rate = format(1, 16)
    new DataView(rate.buffer).setUint32(8, 1, true)
    expect(() => inspectSectionWav(riff(["fmt ", rate], ["data", new Uint8Array(2)]))).toThrow(/rate/i)
  })
})
