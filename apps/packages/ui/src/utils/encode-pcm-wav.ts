import { MAX_SECTION_SOURCE_BYTES } from "./section-wav"

const WAV_HEADER_BYTES = 44
const PCM16_BYTES = 2
const UINT32_MAX = 0xffffffff

/** Encode normalized mono or stereo samples into a section-sized PCM16 WAV. */
export function encodePcm16Wav(channels: readonly Float32Array[], sampleRate: number): ArrayBuffer {
  if (channels.length !== 1 && channels.length !== 2) throw new Error("Expected one or two PCM channels")
  const frames = channels[0].length
  if (frames === 0 || channels.some((channel) => channel.length !== frames)) {
    throw new Error("Expected the same nonzero frame count in all PCM channels")
  }
  const frameBytes = channels.length * PCM16_BYTES
  const byteRate = sampleRate * frameBytes
  if (!Number.isInteger(sampleRate) || sampleRate < 1 || byteRate > UINT32_MAX) {
    throw new RangeError("Invalid PCM sample rate")
  }
  const dataBytes = frames * frameBytes
  if (WAV_HEADER_BYTES + dataBytes > MAX_SECTION_SOURCE_BYTES) throw new RangeError("WAV exceeds 64 MiB")

  const wav = new ArrayBuffer(WAV_HEADER_BYTES + dataBytes)
  const view = new DataView(wav)
  const writeTag = (offset: number, tag: string) => {
    for (let index = 0; index < tag.length; index++) view.setUint8(offset + index, tag.charCodeAt(index))
  }
  writeTag(0, "RIFF")
  view.setUint32(4, wav.byteLength - 8, true)
  writeTag(8, "WAVE")
  writeTag(12, "fmt ")
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, channels.length, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, byteRate, true)
  view.setUint16(32, frameBytes, true)
  view.setUint16(34, 16, true)
  writeTag(36, "data")
  view.setUint32(40, dataBytes, true)

  let offset = WAV_HEADER_BYTES
  for (let frame = 0; frame < frames; frame++) {
    for (const channel of channels) {
      const sample = channel[frame]
      if (!Number.isFinite(sample) || sample < -1 || sample > 1) {
        throw new RangeError("PCM sample is outside the normalized range")
      }
      // The common scale preserves every exact PCM16 sample decoded to a float.
      view.setInt16(offset, Math.min(32767, Math.round(sample * 32768)), true)
      offset += PCM16_BYTES
    }
  }
  return wav
}
