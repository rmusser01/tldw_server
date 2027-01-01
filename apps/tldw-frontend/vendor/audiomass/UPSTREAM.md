# AudioMass fork

The source is from AudioMass commit `21f5ee1362a47be6f0dbe6e4969a15e43d21b044`. The upstream filenames are their original `src/` paths. The MIT notice and upstream third-party notice ship with the runtime. This slice ships no third-party WaveSurfer or region bundle because the retained multitrack renderer draws its own waveform. [Pinned source](https://github.com/pkalogiros/AudioMass/tree/21f5ee1362a47be6f0dbe6e4969a15e43d21b044)

`runtime-assets.json` lists the inputs to the generated WebUI document and its shipped notices. The packager embeds the reviewed classic scripts and styles. The document policy permits only the generated script's SHA-256 hash. This works with Safari releases that resolve CSP's `'self'` against the sandbox's opaque origin. [WebKit fix](https://results.webkit.org/commit?id=315247%40main&repository_id=webkit)

Restart the WebUI dev command after changing a vendored runtime input so it regenerates the document and its policy together.

The fork retains AudioMass's multitrack timeline, canvas waves, playback, offline mixdown, undo state and multitrack context menus. The frame entry replaces the standalone menus, recorder, file picker, project storage and network loading. It uses text transport controls and omits the upstream icon font. The section entry uses the multitrack editor and the pilot’s peak normalization and compression controls. The frame has no project or account session. [Integration design](../../../../Docs/Design/2026-12-10-audio-studio-audiomass-fork.md)

The section editor saves its AudioMass clip positions, trims, envelope boundaries and mixes on a 48 kHz integer frame timebase. The frame validates and reads mono or stereo PCM16/24 WAVs directly, then uses Web Audio when sample-rate conversion is required. Live and offline playback share the same stereo pan, gain and envelope scheduling. The offline path uses a zero-based, exclusive clip end so the last sample survives a round trip.

The frame entry adds labeled keyboard controls for clip selection, trim, split, mute, gain, undo, redo and effects. Effects use a copy of the source, retain source ancestry and quantize the result to the same PCM16 samples used when reopening. The compressor keeps a silent input connected through its lookahead, including in browser builds that stop processing a compressor after its last input ends.

The port enforces the five-minute timeline, source size, decoded memory and operation limits. Older undo/redo entries can be dropped to fit a valid operation. The parent supplies source bytes and owns persistence and microphone access. [Web Audio compressor](https://www.w3.org/TR/webaudio/#DynamicsCompressorNode)
