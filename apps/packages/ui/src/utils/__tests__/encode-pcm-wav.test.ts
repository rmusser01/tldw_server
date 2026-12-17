import { describe, expect, it } from "vitest"
import { encodePcm16Wav } from "../encode-pcm-wav"

describe("encodePcm16Wav", () => {
  it("writes interleaved signed little-endian PCM with exact frame counts", () => {
    const wav = encodePcm16Wav([
      new Float32Array([-1, 0.5, 32767 / 32768]),
      new Float32Array([1, -0.5, 1 / 32768])
    ], 48000)
    const header = new DataView(wav)
    const tag = (offset: number) => new TextDecoder().decode(new Uint8Array(wav, offset, 4))
    expect([tag(0), tag(8), tag(12), tag(36)]).toEqual(["RIFF", "WAVE", "fmt ", "data"])
    expect(header.getUint32(4, true)).toBe(wav.byteLength - 8)
    expect(header.getUint32(16, true)).toBe(16)
    expect(header.getUint16(20, true)).toBe(1)
    expect(header.getUint16(22, true)).toBe(2)
    expect(header.getUint32(24, true)).toBe(48000)
    expect(header.getUint32(28, true)).toBe(192000)
    expect(header.getUint16(32, true)).toBe(4)
    expect(header.getUint16(34, true)).toBe(16)
    expect(header.getUint32(40, true)).toBe(12)
    expect(Array.from({ length: 6 }, (_, index) => header.getInt16(44 + index * 2, true)))
      .toEqual([-32768, 32767, 16384, -16384, 32767, 1])
  })

  it("writes mono at the supplied sample rate", () => {
    const wav = new DataView(encodePcm16Wav([new Float32Array([0, 1 / 32768])], 44100))
    expect(wav.getUint16(22, true)).toBe(1)
    expect(wav.getUint32(24, true)).toBe(44100)
    expect(wav.getUint16(32, true)).toBe(2)
    expect(wav.getUint32(40, true)).toBe(4)
    expect(wav.getInt16(46, true)).toBe(1)
  })

  it("preserves every sample that was decoded from signed 16-bit PCM", () => {
    const samples = Float32Array.from({ length: 65536 }, (_, frame) => (frame - 32768) / 32768)
    const wav = new DataView(encodePcm16Wav([samples], 48000))
    const identical = samples.every((sample, frame) => wav.getInt16(44 + frame * 2, true) / 32768 === sample)
    expect(identical).toBe(true)
  })

  it.each([0, 12.5, 2 ** 32, Number.NaN])("rejects an invalid sample rate of %s", (rate) => {
    expect(() => encodePcm16Wav([new Float32Array(1)], rate)).toThrow(/sample rate/i)
  })

  it("rejects missing, empty, mismatched or excess channels", () => {
    expect(() => encodePcm16Wav([], 48000)).toThrow()
    expect(() => encodePcm16Wav([new Float32Array(0)], 48000)).toThrow()
    expect(() => encodePcm16Wav([new Float32Array(1), new Float32Array(2)], 48000)).toThrow()
    expect(() => encodePcm16Wav([new Float32Array(1), new Float32Array(1), new Float32Array(1)], 48000)).toThrow()
  })

  it.each([Number.NaN, Number.POSITIVE_INFINITY, -1.1, 1.1])("rejects a sample of %s", (sample) => {
    expect(() => encodePcm16Wav([new Float32Array([sample])], 48000)).toThrow(/sample/i)
  })
})
