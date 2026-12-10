# AudioMass fork

The source is from AudioMass commit `21f5ee1362a47be6f0dbe6e4969a15e43d21b044`. The upstream filenames are their original `src/` paths. The MIT notice and upstream third-party notice ship with the runtime. This slice ships no third-party WaveSurfer or region bundle because the retained multitrack renderer draws its own waveform. [Pinned source](https://github.com/pkalogiros/AudioMass/tree/21f5ee1362a47be6f0dbe6e4969a15e43d21b044)

`runtime-assets.json` lists the inputs to the generated WebUI document and its shipped notices. The packager embeds the reviewed classic scripts and styles. The document policy permits only the generated script's SHA-256 hash. This works with Safari releases that resolve CSP's `'self'` against the sandbox's opaque origin. [WebKit fix](https://results.webkit.org/commit?id=315247%40main&repository_id=webkit)

Restart the WebUI dev command after changing a vendored runtime input so it regenerates the document and its policy together.

The fork retains AudioMass's multitrack timeline, canvas waves, playback, offline mixdown, undo state and multitrack context menus. The frame entry replaces the standalone menus, recorder, file picker, project storage and network loading. It uses text transport controls and omits the upstream icon font. The original single-file editor and its effects are outside the fixture slice. The frame has no project or account session. [Integration design](../../../../Docs/Design/2026-12-10-audio-studio-audiomass-fork.md)
