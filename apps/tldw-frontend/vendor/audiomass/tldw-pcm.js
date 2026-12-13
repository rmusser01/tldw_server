((w) => {
  'use strict';

  const RATE = 48_000;
  const MAX_FRAMES = 5 * 60 * RATE;
  const MAX_CLIPS = 64;
  const MAX_WAV_BYTES = 64 * 1024 * 1024;
  const MAX_LIVE_BYTES = 256 * 1024 * 1024;
  const MAX_OPERATION_BYTES = 512 * 1024 * 1024;
  const CROSSFADE_MIN_FRAMES = 240;
  const PCM_GUID = [1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113];
  const COMPRESSOR_LOOKAHEAD = 288;

  // The port exposes these errors, never exception text from the browser or editor.
  class EditorError extends Error {}

  const secondsToEditorFrame = (time) => Math.round(time * RATE);
  const frameToSeconds = (frame) => frame / RATE;
  const startFrame = (clip) => secondsToEditorFrame(clip.start);
  const inFrame = (clip) => secondsToEditorFrame(clip.in || 0);
  const outFrame = (clip) => secondsToEditorFrame(clip.out ?? clip.buffer.duration);
  const endFrame = (clip) => startFrame(clip) + outFrame(clip) - inFrame(clip);
  const renderLengthFrames = (clips) => clips.reduce((end, clip) => Math.max(end, endFrame(clip)), 0);
  const bufferBytes = (buffer) => buffer.length * buffer.numberOfChannels * Float32Array.BYTES_PER_ELEMENT;

  function clipWindow(clip, from, to) {
    const start = Math.max(from, startFrame(clip));
    const end = Math.min(to, endFrame(clip));
    if (end <= start) return null;
    return { start, end, length: end - start, offset: inFrame(clip) + start - startFrame(clip) };
  }

  function inspectWav(wav, media) {
    const invalid = () => new EditorError('Use a complete mono or stereo 16- or 24-bit PCM WAV.');
    if (!(wav instanceof ArrayBuffer) || wav.byteLength < 44) throw invalid();
    if (wav.byteLength > MAX_WAV_BYTES) throw new EditorError('Use a WAV of 64 MiB or less.');
    const header = new DataView(wav);
    const uint32 = (position) => header.getUint32(position, true);
    const uint16 = (position) => header.getUint16(position, true);
    if (
      header.getUint32(0) !== 0x52494646 || uint32(4) + 8 !== wav.byteLength ||
      header.getUint32(8) !== 0x57415645
    ) throw invalid();

    let channels;
    let sampleRate;
    let width;
    let frames;
    let dataOffset;
    for (let offset = 12; offset < wav.byteLength;) {
      if (offset + 8 > wav.byteLength) throw invalid();
      const kind = header.getUint32(offset);
      const size = uint32(offset + 4);
      const body = offset + 8;
      offset = body + size + size % 2;
      if (offset > wav.byteLength) throw invalid();

      if (kind === 0x666d7420) {
        if (channels !== undefined || size < 16 || size === 17) throw invalid();
        const encoding = uint16(body);
        channels = uint16(body + 2);
        sampleRate = uint32(body + 4);
        width = uint16(body + 14) / 8;
        if (encoding === 0xfffe) {
          if (size < 40 || uint16(body + 16) < 22 || uint16(body + 16) > size - 18 ||
            uint16(body + 18) === 0 || uint16(body + 18) > width * 8 ||
            !PCM_GUID.every((byte, i) => header.getUint8(body + 24 + i) === byte)
          ) throw invalid();
        } else if (encoding !== 1) throw invalid();
        if ((channels !== 1 && channels !== 2) || (width !== 2 && width !== 3) ||
          !sampleRate || uint16(body + 12) !== channels * width ||
          uint32(body + 8) !== sampleRate * channels * width
        ) throw invalid();
      } else if (kind === 0x64617461) {
        if (channels === undefined || frames !== undefined) throw invalid();
        dataOffset = body;
        frames = size / (channels * width);
        if (!Number.isSafeInteger(frames) || frames < 1) throw invalid();
      }
    }
    if (frames === undefined) throw invalid();

    const info = {
      frames,
      sample_rate_hz: sampleRate,
      channels,
      sample_width_bytes: width,
      byte_length: wav.byteLength,
    };
    if (media !== undefined &&
      (!media || Object.keys(info).some((field) => media[field] !== info[field]))
    ) throw new EditorError('WAV metadata does not match the saved source.');
    const resampledFrames = frames * RATE / sampleRate;
    return {
      ...info,
      dataOffset,
      framesAt48k: Math.floor(resampledFrames),
      decodedBytes: Math.ceil(resampledFrames) * channels * Float32Array.BYTES_PER_ELEMENT,
    };
  }

  async function decodeWav(wav, media, reserve) {
    const info = inspectWav(wav, media);
    if (!info.framesAt48k) throw new EditorError('WAV is shorter than one editor frame.');
    if (info.decodedBytes > MAX_LIVE_BYTES)
      throw new EditorError('This WAV exceeds the 256 MiB decoded audio limit. Use a shorter source.');
    const nativeBytes = info.frames * info.channels * Float32Array.BYTES_PER_ELEMENT;
    const resample = info.sample_rate_hz !== RATE;
    reserve(info.decodedBytes, info.byte_length + nativeBytes + (resample ? info.decodedBytes : 0));

    const Ctx = w.OfflineAudioContext || w.webkitOfflineAudioContext;
    try {
      const ctx = new Ctx(info.channels, resample ? info.framesAt48k : 1, RATE);
      const native = ctx.createBuffer(info.channels, info.frames, info.sample_rate_hz);
      const data = new DataView(wav);
      const width = info.sample_width_bytes;
      for (let channel = 0; channel < info.channels; channel++) {
        const samples = native.getChannelData(channel);
        let offset = info.dataOffset + channel * width;
        for (let frame = 0; frame < samples.length; frame++, offset += width * info.channels) {
          // Reading integers directly also handles valid one-frame sources and exact PCM16 round trips.
          samples[frame] = width === 2
            ? data.getInt16(offset, true) / 32_768
            : ((data.getInt16(offset + 1, true) << 8) | data.getUint8(offset)) / 8_388_608;
        }
      }
      if (!resample) return { buffer: native, info };
      const source = ctx.createBufferSource();
      source.buffer = native;
      source.connect(ctx.destination);
      source.start();
      const buffer = await ctx.startRendering();
      if (buffer.numberOfChannels !== info.channels || buffer.sampleRate !== RATE ||
        buffer.length !== info.framesAt48k || bufferBytes(buffer) > info.decodedBytes)
        throw new EditorError('The decoded WAV length or channel count is incompatible with the section.');
      return { buffer, info };
    } catch (error) {
      if (error instanceof EditorError) throw error;
      throw new EditorError('This browser could not decode the PCM WAV at its sample rate.');
    }
  }

  function mixWorkingBytes(frames) {
    if (!Number.isInteger(frames) || frames < 1 || frames > MAX_FRAMES)
      throw new EditorError('Add audio within the five-minute section limit before rendering a mix.');
    return frames * 2 * (Float32Array.BYTES_PER_ELEMENT * 2 + 2) + 44;
  }

  function recordingCapacity(timelineFrames, liveBytes, workingOverheadBytes) {
    if (timelineFrames < RATE / 1_000)
      throw new EditorError('Trim the selected track to make room for another take.');
    const stereoFloatBytes = 2 * Float32Array.BYTES_PER_ELEMENT;
    const stereoWorkingBytes = stereoFloatBytes + 2 * Int16Array.BYTES_PER_ELEMENT;
    const liveFrames = Math.floor((MAX_LIVE_BYTES - liveBytes) / stereoFloatBytes);
    const workingFrames = Math.floor((MAX_OPERATION_BYTES - liveBytes - workingOverheadBytes) / stereoWorkingBytes);
    if (liveFrames < RATE / 1_000)
      throw new EditorError('This would exceed the 256 MiB decoded audio limit. Remove audio before recording.');
    if (workingFrames < RATE / 1_000)
      throw new EditorError('This would exceed the audio working memory limit. Remove audio before recording.');
    const frames = Math.min(timelineFrames, liveFrames, workingFrames);
    return { frames, decodedBytes: frames * stereoFloatBytes, workingBytes: workingOverheadBytes + frames * stereoWorkingBytes };
  }

  function overlapFrames(first, second) {
    if (!first || !second || first.track !== second.track) return null;
    const start = Math.max(startFrame(first), startFrame(second));
    const end = Math.min(endFrame(first), endFrame(second));
    return end - start > CROSSFADE_MIN_FRAMES ? [start, end] : null;
  }

  function mixGain(track, clip, hasSolo) {
    if (!track || track.mute || clip.mute || (hasSolo && !track.solo)) return 0;
    return (track.vol ?? 1) * (clip.vol ?? 1);
  }

  function envelopePoints(clip, configured, from, to) {
    const start = startFrame(clip);
    const end = endFrame(clip);
    const fadeIn = secondsToEditorFrame(clip.fi || 0);
    const fadeOut = secondsToEditorFrame(clip.fo || 0);
    const crossfades = [];
    const frames = new Set([start, end]);

    function addSpan(a, b) {
      if (b <= a) return;
      const steps = Math.min(b - a, Math.max(4, Math.min(24, Math.floor((b - a) / 1440))));
      for (let step = 0; step <= steps; step++) frames.add(Math.round(a + (b - a) * step / steps));
    }

    if (fadeIn) addSpan(start, start + fadeIn);
    if (fadeOut) addSpan(end - fadeOut, end);
    for (const other of configured) {
      const overlap = overlapFrames(clip, other);
      if (!overlap) continue;
      const [a, b] = overlap;
      const fadesOut = start < startFrame(other) || (start === startFrame(other) && clip.id < other.id);
      crossfades.push({ a, b, fadesOut });
      addSpan(a, b);
      if (a > start) frames.add(a - 1);
      if (b < end) frames.add(b + 1);
    }

    function gainAt(frame) {
      let crossfadeGain = 1;
      let crossing = false;
      for (const { a, b, fadesOut } of crossfades) {
        if (frame < a || frame > b) continue;
        const angle = (frame - a) / (b - a) * Math.PI / 2;
        crossfadeGain *= fadesOut ? Math.cos(angle) : Math.sin(angle);
        crossing = true;
      }
      if (crossing) return crossfadeGain;
      if (fadeIn && frame < start + fadeIn) return ((frame - start) / fadeIn) ** 2;
      if (fadeOut && frame > end - fadeOut) return ((end - frame) / fadeOut) ** 2;
      return 1;
    }

    const points = Array.from(frames).sort((a, b) => a - b).map((frame) => ({ frame, gain: gainAt(frame) }));
    function sampleAt(frame) {
      const next = points.findIndex((point) => point.frame >= frame);
      const after = points[next];
      if (after.frame === frame) return after;
      const before = points[next - 1];
      const gain = before.gain + (after.gain - before.gain) * (frame - before.frame) / (after.frame - before.frame);
      return { frame, gain };
    }
    return [sampleAt(from), ...points.filter(({ frame }) => frame > from && frame < to), sampleAt(to)];
  }

  function quantizeSample(sample) {
    if (!Number.isFinite(sample) || sample < -1 || sample > 1)
      throw new EditorError('Audio exceeds the PCM range. Reduce the gain and try again.');
    return Math.min(32_767, Math.round(sample * 32_768)) / 32_768;
  }

  async function processEffect(buffer, from, to, effect, reserve) {
    if (from < 0 || to > buffer.length || from >= to) throw new EditorError('Select audio to apply an effect.');
    const channels = buffer.numberOfChannels;
    const frames = to - from;
    const bytes = bufferBytes(buffer);
    if (bytes / 2 + 44 > MAX_WAV_BYTES)
      throw new EditorError('The processed WAV would exceed 64 MiB. Use a shorter source.');

    let peak = 0;
    if (effect === 'normalize') {
      for (let c = 0; c < channels; c++) {
        const samples = buffer.getChannelData(c);
        for (let i = from; i < to; i++) peak = Math.max(peak, Math.abs(samples[i]));
      }
      if (!peak) return buffer;
    }
    const compress = effect === 'compress';
    const working = compress ? (frames + COMPRESSOR_LOOKAHEAD) * channels * 4 : 0;
    reserve(bytes, bytes + working);

    const Ctx = w.OfflineAudioContext || w.webkitOfflineAudioContext;
    const ctx = new Ctx(channels, compress ? frames + COMPRESSOR_LOOKAHEAD : 1, RATE);
    let processed;
    if (compress) {
      const source = ctx.createBufferSource();
      const compressor = ctx.createDynamicsCompressor();
      // Firefox stops the compressor when its input node ends. Keep silence connected through the lookahead.
      const tail = ctx.createConstantSource();
      tail.offset.value = 0;
      tail.connect(compressor);
      tail.start();
      source.buffer = buffer;
      source.connect(compressor);
      compressor.connect(ctx.destination);
      source.start(0, frameToSeconds(from), frameToSeconds(frames));
      processed = await ctx.startRendering();
    }

    const result = ctx.createBuffer(channels, buffer.length, RATE);
    for (let c = 0; c < channels; c++) {
      const input = buffer.getChannelData(c);
      const output = result.getChannelData(c);
      const segment = processed?.getChannelData(c);
      for (let i = 0; i < input.length; i++) {
        let sample = input[i];
        if (i >= from && i < to)
          sample = compress ? segment[i - from + COMPRESSOR_LOOKAHEAD] : sample / peak;
        output[i] = quantizeSample(sample);
      }
    }
    return result;
  }

  w.TldwAudioPcm = Object.freeze({
    RATE, MAX_FRAMES, MAX_CLIPS, MAX_WAV_BYTES, MAX_LIVE_BYTES, MAX_OPERATION_BYTES, EditorError,
    secondsToEditorFrame, frameToSeconds, startFrame, inFrame, outFrame, endFrame,
    renderLengthFrames, clipWindow, bufferBytes, inspectWav, decodeWav, mixWorkingBytes, recordingCapacity,
    overlapFrames, mixGain, envelopePoints, quantizeSample, processEffect,
  });
})(window);
