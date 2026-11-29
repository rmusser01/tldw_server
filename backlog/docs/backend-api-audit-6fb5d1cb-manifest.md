---
id: DOC-1
title: Backend API audit manifest at 6fb5d1cb
---

Audit tracking task TASK-15721. Git commit `6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2`.

The inventory contains **2,839 tracked paths**. SHA-256 of the UTF-8, repository-relative paths, lexicographically sorted with an LF after every path, is `388ebd4e69c0363fde5798a7e4b1c043ad2c69b9a9a1e945a5ada88c10c5a045`.

Each numbered line is an immutable manifest entry. IDs follow global repository-path order and are grouped below by feature and implementation role. Reproduce the file set by taking each bracketed ID's path and checking it against `git ls-tree -r --name-only` at the commit. Use `git show <commit>:<path>` for the implementation. The tracker records the reviewed IDs separately.

Included surfaces cover v1/v2 routes and dependencies, domain code, data stores and migrations, worker lifecycle, first-party runtime configuration and packaging. External paths cover the bundled MCP package imported by the server, the setup manager's OmniVoice installer, Docker entrypoints, and the first-party ACP and virtualization runtimes. Test-only router registration is included because it exists in the application. Tests, specification documents, fixtures, examples, smoke-only image build scripts, browser clients and assets, third-party bundles, model weights and benchmark data are contextual evidence. They do not contribute to implementation counts.

## Agents, tools and sandbox (168)

### core/Agent_Client_Protocol

```text
[0620] tldw_Server_API/app/core/Agent_Client_Protocol/__init__.py
[0621] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/__init__.py
[0622] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/base.py
[0623] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/factory.py
[0624] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/mcp_adapter.py
[0625] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/mcp_llm_caller.py
[0626] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/mcp_runners.py
[0627] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/mcp_tool_presentation.py
[0628] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/mcp_transport.py
[0629] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/mcp_transports/__init__.py
[0630] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/mcp_transports/sse.py
[0631] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/mcp_transports/stdio.py
[0632] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/mcp_transports/streamable_http.py
[0633] tldw_Server_API/app/core/Agent_Client_Protocol/adapters/stdio_adapter.py
[0634] tldw_Server_API/app/core/Agent_Client_Protocol/agent_registry.py
[0635] tldw_Server_API/app/core/Agent_Client_Protocol/config.py
[0636] tldw_Server_API/app/core/Agent_Client_Protocol/consumers/__init__.py
[0637] tldw_Server_API/app/core/Agent_Client_Protocol/consumers/audit_logger.py
[0638] tldw_Server_API/app/core/Agent_Client_Protocol/consumers/base.py
[0639] tldw_Server_API/app/core/Agent_Client_Protocol/consumers/checkpoint_consumer.py
[0640] tldw_Server_API/app/core/Agent_Client_Protocol/consumers/metrics_recorder.py
[0641] tldw_Server_API/app/core/Agent_Client_Protocol/consumers/replay_utils.py
[0642] tldw_Server_API/app/core/Agent_Client_Protocol/consumers/sse_consumer.py
[0643] tldw_Server_API/app/core/Agent_Client_Protocol/consumers/ws_broadcaster.py
[0644] tldw_Server_API/app/core/Agent_Client_Protocol/event_bus.py
[0645] tldw_Server_API/app/core/Agent_Client_Protocol/events.py
[0646] tldw_Server_API/app/core/Agent_Client_Protocol/execution_health.py
[0647] tldw_Server_API/app/core/Agent_Client_Protocol/governance_filter.py
[0648] tldw_Server_API/app/core/Agent_Client_Protocol/health_monitor.py
[0649] tldw_Server_API/app/core/Agent_Client_Protocol/merge_utils.py
[0650] tldw_Server_API/app/core/Agent_Client_Protocol/metrics.py
[0651] tldw_Server_API/app/core/Agent_Client_Protocol/multiplex/__init__.py
[0652] tldw_Server_API/app/core/Agent_Client_Protocol/multiplex/manager.py
[0653] tldw_Server_API/app/core/Agent_Client_Protocol/multiplex/protocol.py
[0654] tldw_Server_API/app/core/Agent_Client_Protocol/permission_decision_service.py
[0655] tldw_Server_API/app/core/Agent_Client_Protocol/permission_tiers.py
[0656] tldw_Server_API/app/core/Agent_Client_Protocol/policy_conditions.py
[0657] tldw_Server_API/app/core/Agent_Client_Protocol/prompt_utils.py
[0658] tldw_Server_API/app/core/Agent_Client_Protocol/runner_client.py
[0659] tldw_Server_API/app/core/Agent_Client_Protocol/sandbox_bridge.py
[0660] tldw_Server_API/app/core/Agent_Client_Protocol/sandbox_runner_client.py
[0661] tldw_Server_API/app/core/Agent_Client_Protocol/stdio_client.py
[0662] tldw_Server_API/app/core/Agent_Client_Protocol/stream_client.py
[0663] tldw_Server_API/app/core/Agent_Client_Protocol/templates.py
[0664] tldw_Server_API/app/core/Agent_Client_Protocol/tool_executor.py
[0665] tldw_Server_API/app/core/Agent_Client_Protocol/tool_gate.py
[0666] tldw_Server_API/app/core/Agent_Client_Protocol/triggers.py
```

### core/Agent_Orchestration

```text
[0667] tldw_Server_API/app/core/Agent_Orchestration/__init__.py
[0668] tldw_Server_API/app/core/Agent_Orchestration/artifact_promotion.py
[0669] tldw_Server_API/app/core/Agent_Orchestration/completion_signals.py
[0670] tldw_Server_API/app/core/Agent_Orchestration/models.py
[0671] tldw_Server_API/app/core/Agent_Orchestration/orchestration_service.py
```

### core/Sandbox

```text
[1975] tldw_Server_API/app/core/Sandbox/__init__.py
[1976] tldw_Server_API/app/core/Sandbox/audit_metadata.py
[1977] tldw_Server_API/app/core/Sandbox/event_bridge.py
[1978] tldw_Server_API/app/core/Sandbox/exceptions.py
[1979] tldw_Server_API/app/core/Sandbox/image_store.py
[1980] tldw_Server_API/app/core/Sandbox/limits.py
[1981] tldw_Server_API/app/core/Sandbox/macos_diagnostics.py
[1982] tldw_Server_API/app/core/Sandbox/macos_virtualization/__init__.py
[1983] tldw_Server_API/app/core/Sandbox/macos_virtualization/helper_client.py
[1984] tldw_Server_API/app/core/Sandbox/macos_virtualization/models.py
[1985] tldw_Server_API/app/core/Sandbox/middleware.py
[1986] tldw_Server_API/app/core/Sandbox/models.py
[1987] tldw_Server_API/app/core/Sandbox/network_policy.py
[1988] tldw_Server_API/app/core/Sandbox/operator_evidence.py
[1989] tldw_Server_API/app/core/Sandbox/operator_status.py
[1990] tldw_Server_API/app/core/Sandbox/orchestrator.py
[1991] tldw_Server_API/app/core/Sandbox/policy.py
[1992] tldw_Server_API/app/core/Sandbox/pool.py
[1993] tldw_Server_API/app/core/Sandbox/run_status_taxonomy.py
[1994] tldw_Server_API/app/core/Sandbox/runners/docker_runner.py
[1995] tldw_Server_API/app/core/Sandbox/runners/firecracker_runner.py
[1996] tldw_Server_API/app/core/Sandbox/runners/lima_enforcer.py
[1997] tldw_Server_API/app/core/Sandbox/runners/lima_runner.py
[1998] tldw_Server_API/app/core/Sandbox/runners/resource_limits.py
[1999] tldw_Server_API/app/core/Sandbox/runners/seatbelt_policy.py
[2000] tldw_Server_API/app/core/Sandbox/runners/seatbelt_runner.py
[2001] tldw_Server_API/app/core/Sandbox/runners/vz_common.py
[2002] tldw_Server_API/app/core/Sandbox/runners/vz_linux_runner.py
[2003] tldw_Server_API/app/core/Sandbox/runners/vz_macos_runner.py
[2004] tldw_Server_API/app/core/Sandbox/runners/worktree_runner.py
[2005] tldw_Server_API/app/core/Sandbox/runtime_capabilities.py
[2006] tldw_Server_API/app/core/Sandbox/service.py
[2007] tldw_Server_API/app/core/Sandbox/snapshots.py
[2008] tldw_Server_API/app/core/Sandbox/store.py
[2009] tldw_Server_API/app/core/Sandbox/streams.py
[2010] tldw_Server_API/app/core/Sandbox/utils.py
[2011] tldw_Server_API/app/core/Sandbox/vz_guest_agent.py
[2012] tldw_Server_API/app/core/Sandbox/vz_reconciliation.py
[2013] tldw_Server_API/app/core/Sandbox/workspace_volumes.py
```

### core/Skills

```text
[2083] tldw_Server_API/app/core/Skills/__init__.py
[2084] tldw_Server_API/app/core/Skills/builtin/__init__.py
[2085] tldw_Server_API/app/core/Skills/context_integration.py
[2086] tldw_Server_API/app/core/Skills/exceptions.py
[2087] tldw_Server_API/app/core/Skills/skill_executor.py
[2088] tldw_Server_API/app/core/Skills/skill_parser.py
[2089] tldw_Server_API/app/core/Skills/skills_service.py
```

### core/Tools

```text
[2247] tldw_Server_API/app/core/Tools/tool_executor.py
```

### first-party Go agent

```text
[2808] tools/tldw-agent/cmd/tldw-agent-acp/main.go
[2809] tools/tldw-agent/cmd/tldw-agent-guest/main.go
[2810] tools/tldw-agent/cmd/tldw-agent-host/main.go
[2812] tools/tldw-agent/internal/acp/conn.go
[2813] tools/tldw-agent/internal/acp/runner.go
[2814] tools/tldw-agent/internal/acp/stdio.go
[2815] tools/tldw-agent/internal/acp/terminal.go
[2816] tools/tldw-agent/internal/acp/types.go
[2817] tools/tldw-agent/internal/config/config.go
[2818] tools/tldw-agent/internal/guest/exec.go
[2819] tools/tldw-agent/internal/guest/process_linux.go
[2820] tools/tldw-agent/internal/guest/process_unsupported.go
[2821] tools/tldw-agent/internal/guest/server.go
[2822] tools/tldw-agent/internal/guest/transport.go
[2823] tools/tldw-agent/internal/guest/types.go
[2824] tools/tldw-agent/internal/guest/vsock_client.go
[2825] tools/tldw-agent/internal/guest/vsock_socket_linux.go
[2826] tools/tldw-agent/internal/guest/vsock_socket_unsupported.go
[2827] tools/tldw-agent/internal/mcp/server.go
[2828] tools/tldw-agent/internal/mcp/tools/exec.go
[2829] tools/tldw-agent/internal/mcp/tools/fs.go
[2830] tools/tldw-agent/internal/mcp/tools/git.go
[2831] tools/tldw-agent/internal/mcp/tools/search.go
[2832] tools/tldw-agent/internal/native/framing.go
[2833] tools/tldw-agent/internal/native/handler.go
[2834] tools/tldw-agent/internal/types/types.go
[2835] tools/tldw-agent/internal/workspace/session.go
```

### guest runtime

```text
[2836] tools/vz-linux-image/bin/tldw-agent-guest-wrapper
[2837] tools/vz-linux-image/cloud-init/user-data
[2838] tools/vz-linux-image/systemd/tldw-agent-guest.service
[2839] tools/vz-linux-image/systemd/workspace.mount
```

### macOS virtualization helper

```text
[2788] tools/macos-vz-helper/Package.swift
[2789] tools/macos-vz-helper/Sources/Guest/GuestAgentInfo.swift
[2790] tools/macos-vz-helper/Sources/Guest/VSockBridge.swift
[2791] tools/macos-vz-helper/Sources/Guest/VSockListener.swift
[2792] tools/macos-vz-helper/Sources/Guest/VSockSession.swift
[2793] tools/macos-vz-helper/Sources/Guest/VSockSessionManager.swift
[2794] tools/macos-vz-helper/Sources/Protocol/Request.swift
[2795] tools/macos-vz-helper/Sources/Protocol/Response.swift
[2796] tools/macos-vz-helper/Sources/Server/HelperService.swift
[2797] tools/macos-vz-helper/Sources/Server/UnixSocketServer.swift
[2798] tools/macos-vz-helper/Sources/Templates/BundleTemplateResolver.swift
[2799] tools/macos-vz-helper/Sources/Templates/RawDiskTemplateResolver.swift
[2800] tools/macos-vz-helper/Sources/Templates/TemplateBootSpec.swift
[2801] tools/macos-vz-helper/Sources/Templates/TemplateManifest.swift
[2802] tools/macos-vz-helper/Sources/Templates/TemplateValidator.swift
[2803] tools/macos-vz-helper/Sources/VM/VMRegistry.swift
[2804] tools/macos-vz-helper/Sources/VM/VZLinuxConfigurationBuilder.swift
[2805] tools/macos-vz-helper/Sources/VM/VZLinuxVMManager.swift
[2806] tools/macos-vz-helper/Sources/VM/VirtualizationLinuxBootDriver.swift
[2807] tools/macos-vz-helper/Sources/main.swift
```

### services and workers

```text
[2533] tldw_Server_API/app/services/acp_runtime_policy_service.py
```

### v1/endpoints

```text
[0203] tldw_Server_API/app/api/v1/endpoints/acp_multiplex.py
[0204] tldw_Server_API/app/api/v1/endpoints/acp_permissions.py
[0205] tldw_Server_API/app/api/v1/endpoints/acp_schedules.py
[0206] tldw_Server_API/app/api/v1/endpoints/acp_triggers.py
[0239] tldw_Server_API/app/api/v1/endpoints/agent_client_protocol.py
[0240] tldw_Server_API/app/api/v1/endpoints/agent_orchestration.py
[0241] tldw_Server_API/app/api/v1/endpoints/archetype_endpoints.py
[0397] tldw_Server_API/app/api/v1/endpoints/sandbox.py
[0398] tldw_Server_API/app/api/v1/endpoints/sandbox_service.py
[0399] tldw_Server_API/app/api/v1/endpoints/sandbox_workspace_diagnostics.py
[0406] tldw_Server_API/app/api/v1/endpoints/skills.py
[0426] tldw_Server_API/app/api/v1/endpoints/tools.py
```

### v1/schemas

```text
[0464] tldw_Server_API/app/api/v1/schemas/agent_client_protocol.py
[0467] tldw_Server_API/app/api/v1/schemas/archetype_schemas.py
[0568] tldw_Server_API/app/api/v1/schemas/sandbox_schemas.py
[0573] tldw_Server_API/app/api/v1/schemas/skills_schemas.py
[0584] tldw_Server_API/app/api/v1/schemas/tools.py
```


## Audio, speech and voices (104)

### core/Audio

```text
[0672] tldw_Server_API/app/core/Audio/__init__.py
[0673] tldw_Server_API/app/core/Audio/dictation_error_taxonomy.py
[0674] tldw_Server_API/app/core/Audio/error_payloads.py
[0675] tldw_Server_API/app/core/Audio/quota_helpers.py
[0676] tldw_Server_API/app/core/Audio/streaming_exceptions.py
[0677] tldw_Server_API/app/core/Audio/streaming_service.py
[0678] tldw_Server_API/app/core/Audio/tokenizer_service.py
[0679] tldw_Server_API/app/core/Audio/transcription_service.py
[0680] tldw_Server_API/app/core/Audio/tts_service.py
```

### core/Audiobooks

```text
[0681] tldw_Server_API/app/core/Audiobooks/__init__.py
[0682] tldw_Server_API/app/core/Audiobooks/alignment_utils.py
[0683] tldw_Server_API/app/core/Audiobooks/subtitle_generator.py
[0684] tldw_Server_API/app/core/Audiobooks/subtitle_parser.py
[0685] tldw_Server_API/app/core/Audiobooks/tag_parser.py
```

### core/TTS

```text
[2159] tldw_Server_API/app/core/TTS/__init__.py
[2160] tldw_Server_API/app/core/TTS/adapter_registry.py
[2161] tldw_Server_API/app/core/TTS/adapters/__init__.py
[2162] tldw_Server_API/app/core/TTS/adapters/base.py
[2163] tldw_Server_API/app/core/TTS/adapters/chatterbox_adapter.py
[2164] tldw_Server_API/app/core/TTS/adapters/dia_adapter.py
[2165] tldw_Server_API/app/core/TTS/adapters/echo_tts_adapter.py
[2166] tldw_Server_API/app/core/TTS/adapters/elevenlabs_adapter.py
[2167] tldw_Server_API/app/core/TTS/adapters/higgs_adapter.py
[2168] tldw_Server_API/app/core/TTS/adapters/index_tts_adapter.py
[2169] tldw_Server_API/app/core/TTS/adapters/kitten_tts_adapter.py
[2170] tldw_Server_API/app/core/TTS/adapters/kokoro_adapter.py
[2171] tldw_Server_API/app/core/TTS/adapters/luxtts_adapter.py
[2172] tldw_Server_API/app/core/TTS/adapters/neutts_adapter.py
[2173] tldw_Server_API/app/core/TTS/adapters/omnivoice_adapter.py
[2174] tldw_Server_API/app/core/TTS/adapters/omnivoice_runtime.py
[2175] tldw_Server_API/app/core/TTS/adapters/omnivoice_sidecar_protocol.py
[2176] tldw_Server_API/app/core/TTS/adapters/omnivoice_sidecar_server.py
[2177] tldw_Server_API/app/core/TTS/adapters/omnivoice_sidecar_supervisor.py
[2178] tldw_Server_API/app/core/TTS/adapters/openai_adapter.py
[2179] tldw_Server_API/app/core/TTS/adapters/pocket_tts_adapter.py
[2180] tldw_Server_API/app/core/TTS/adapters/pocket_tts_cpp_adapter.py
[2181] tldw_Server_API/app/core/TTS/adapters/pocket_tts_cpp_runtime.py
[2182] tldw_Server_API/app/core/TTS/adapters/qwen3_runtime_base.py
[2183] tldw_Server_API/app/core/TTS/adapters/qwen3_runtime_mlx.py
[2184] tldw_Server_API/app/core/TTS/adapters/qwen3_runtime_remote.py
[2185] tldw_Server_API/app/core/TTS/adapters/qwen3_runtime_upstream.py
[2186] tldw_Server_API/app/core/TTS/adapters/qwen3_tts_adapter.py
[2187] tldw_Server_API/app/core/TTS/adapters/supertonic2_adapter.py
[2188] tldw_Server_API/app/core/TTS/adapters/supertonic_adapter.py
[2189] tldw_Server_API/app/core/TTS/adapters/vibevoice_adapter.py
[2190] tldw_Server_API/app/core/TTS/adapters/vibevoice_realtime_adapter.py
[2191] tldw_Server_API/app/core/TTS/audio_converter.py
[2192] tldw_Server_API/app/core/TTS/audio_utils.py
[2193] tldw_Server_API/app/core/TTS/chatterbox_catalog.py
[2194] tldw_Server_API/app/core/TTS/circuit_breaker.py
[2195] tldw_Server_API/app/core/TTS/phoneme_overrides.py
[2196] tldw_Server_API/app/core/TTS/realtime_session.py
[2197] tldw_Server_API/app/core/TTS/streaming_audio_writer.py
[2198] tldw_Server_API/app/core/TTS/tts_config.py
[2199] tldw_Server_API/app/core/TTS/tts_exceptions.py
[2200] tldw_Server_API/app/core/TTS/tts_jobs_worker.py
[2201] tldw_Server_API/app/core/TTS/tts_request_resolution.py
[2202] tldw_Server_API/app/core/TTS/tts_resource_manager.py
[2203] tldw_Server_API/app/core/TTS/tts_service_v2.py
[2204] tldw_Server_API/app/core/TTS/tts_validation.py
[2205] tldw_Server_API/app/core/TTS/utils.py
[2206] tldw_Server_API/app/core/TTS/vendors/__init__.py
[2207] tldw_Server_API/app/core/TTS/vendors/kittentts_compat.py
[2208] tldw_Server_API/app/core/TTS/vendors/neuttsair/__init__.py
[2209] tldw_Server_API/app/core/TTS/vendors/neuttsair/neutts.py
[2210] tldw_Server_API/app/core/TTS/vendors/supertonic/__init__.py
[2211] tldw_Server_API/app/core/TTS/vendors/supertonic/helper.py
[2212] tldw_Server_API/app/core/TTS/vendors/supertonic2/__init__.py
[2213] tldw_Server_API/app/core/TTS/vendors/supertonic2/helper.py
[2214] tldw_Server_API/app/core/TTS/voice_manager.py
[2215] tldw_Server_API/app/core/TTS/waveform_streamer.py
```

### core/VoiceAssistant

```text
[2332] tldw_Server_API/app/core/VoiceAssistant/__init__.py
[2333] tldw_Server_API/app/core/VoiceAssistant/db_helpers.py
[2334] tldw_Server_API/app/core/VoiceAssistant/intent_parser.py
[2335] tldw_Server_API/app/core/VoiceAssistant/registry.py
[2336] tldw_Server_API/app/core/VoiceAssistant/router.py
[2337] tldw_Server_API/app/core/VoiceAssistant/schemas.py
[2338] tldw_Server_API/app/core/VoiceAssistant/session.py
[2339] tldw_Server_API/app/core/VoiceAssistant/workflow_handler.py
```

### server-invoked setup installer

```text
[0020] Helper_Scripts/TTS_Installers/install_tts_omnivoice_sidecar.py
[0021] Helper_Scripts/__init__.py
```

### services and workers

```text
[2574] tldw_Server_API/app/services/audio_jobs_worker.py
[2575] tldw_Server_API/app/services/audio_transcribe_gpu_worker.py
[2576] tldw_Server_API/app/services/audiobook_jobs_worker.py
[2746] tldw_Server_API/app/services/tts_history_cleanup_service.py
```

### v1/endpoints

```text
[0242] tldw_Server_API/app/api/v1/endpoints/audio/__init__.py
[0243] tldw_Server_API/app/api/v1/endpoints/audio/audio.py
[0244] tldw_Server_API/app/api/v1/endpoints/audio/audio_health.py
[0245] tldw_Server_API/app/api/v1/endpoints/audio/audio_history.py
[0246] tldw_Server_API/app/api/v1/endpoints/audio/audio_jobs.py
[0247] tldw_Server_API/app/api/v1/endpoints/audio/audio_presets.py
[0248] tldw_Server_API/app/api/v1/endpoints/audio/audio_streaming.py
[0249] tldw_Server_API/app/api/v1/endpoints/audio/audio_tokenizer.py
[0250] tldw_Server_API/app/api/v1/endpoints/audio/audio_transcriptions.py
[0251] tldw_Server_API/app/api/v1/endpoints/audio/audio_tts.py
[0252] tldw_Server_API/app/api/v1/endpoints/audio/audio_voice_conversion.py
[0253] tldw_Server_API/app/api/v1/endpoints/audio/audio_voices.py
[0254] tldw_Server_API/app/api/v1/endpoints/audio/audiobooks.py
[0437] tldw_Server_API/app/api/v1/endpoints/voice_assistant.py
```

### v1/schemas

```text
[0468] tldw_Server_API/app/api/v1/schemas/audio_health.py
[0469] tldw_Server_API/app/api/v1/schemas/audio_presets.py
[0470] tldw_Server_API/app/api/v1/schemas/audio_schemas.py
[0471] tldw_Server_API/app/api/v1/schemas/audiobook_schemas.py
[0594] tldw_Server_API/app/api/v1/schemas/voice_assistant_schemas.py
```


## Chat, characters, prompts and persona (330)

### core/Character_Chat

```text
[0805] tldw_Server_API/app/core/Character_Chat/Character_Chat_Lib_facade.py
[0806] tldw_Server_API/app/core/Character_Chat/__init__.py
[0807] tldw_Server_API/app/core/Character_Chat/ccv3_parser.py
[0808] tldw_Server_API/app/core/Character_Chat/character_limits.py
[0809] tldw_Server_API/app/core/Character_Chat/character_rate_limiter.py
[0810] tldw_Server_API/app/core/Character_Chat/chat_dictionary.py
[0811] tldw_Server_API/app/core/Character_Chat/chat_grammar.py
[0812] tldw_Server_API/app/core/Character_Chat/constants.py
[0813] tldw_Server_API/app/core/Character_Chat/modules/__init__.py
[0814] tldw_Server_API/app/core/Character_Chat/modules/character_chat.py
[0815] tldw_Server_API/app/core/Character_Chat/modules/character_db.py
[0816] tldw_Server_API/app/core/Character_Chat/modules/character_generation_presets.py
[0817] tldw_Server_API/app/core/Character_Chat/modules/character_io.py
[0818] tldw_Server_API/app/core/Character_Chat/modules/character_memory_extraction.py
[0819] tldw_Server_API/app/core/Character_Chat/modules/character_prompt_presets.py
[0820] tldw_Server_API/app/core/Character_Chat/modules/character_templates.py
[0821] tldw_Server_API/app/core/Character_Chat/modules/character_utils.py
[0822] tldw_Server_API/app/core/Character_Chat/modules/character_validation.py
[0823] tldw_Server_API/app/core/Character_Chat/modules/persona_exemplar_embeddings.py
[0824] tldw_Server_API/app/core/Character_Chat/modules/persona_exemplar_selector.py
[0825] tldw_Server_API/app/core/Character_Chat/modules/persona_exemplar_telemetry.py
[0826] tldw_Server_API/app/core/Character_Chat/regex_safety.py
[0827] tldw_Server_API/app/core/Character_Chat/world_book_manager.py
[0828] tldw_Server_API/app/core/Character_Chat/world_book_prompt_context.py
```

### core/Chat

```text
[0829] tldw_Server_API/app/core/Chat/Chat_Deps.py
[0830] tldw_Server_API/app/core/Chat/Workflows.py
[0831] tldw_Server_API/app/core/Chat/__init__.py
[0832] tldw_Server_API/app/core/Chat/chat_characters.py
[0833] tldw_Server_API/app/core/Chat/chat_dictionary.py
[0834] tldw_Server_API/app/core/Chat/chat_exceptions.py
[0835] tldw_Server_API/app/core/Chat/chat_helpers.py
[0836] tldw_Server_API/app/core/Chat/chat_history.py
[0837] tldw_Server_API/app/core/Chat/chat_logging.py
[0838] tldw_Server_API/app/core/Chat/chat_loop_approval.py
[0839] tldw_Server_API/app/core/Chat/chat_loop_engine.py
[0840] tldw_Server_API/app/core/Chat/chat_loop_store.py
[0841] tldw_Server_API/app/core/Chat/chat_metrics.py
[0842] tldw_Server_API/app/core/Chat/chat_orchestrator.py
[0843] tldw_Server_API/app/core/Chat/chat_service.py
[0844] tldw_Server_API/app/core/Chat/command_authorization.py
[0845] tldw_Server_API/app/core/Chat/command_router.py
[0846] tldw_Server_API/app/core/Chat/completion_pipeline.py
[0847] tldw_Server_API/app/core/Chat/conversation_enrichment.py
[0848] tldw_Server_API/app/core/Chat/document_generator.py
[0849] tldw_Server_API/app/core/Chat/message_utils.py
[0850] tldw_Server_API/app/core/Chat/moderation_pipeline.py
[0851] tldw_Server_API/app/core/Chat/orchestrator/__init__.py
[0852] tldw_Server_API/app/core/Chat/orchestrator/error_mapping.py
[0853] tldw_Server_API/app/core/Chat/orchestrator/provider_resolution.py
[0854] tldw_Server_API/app/core/Chat/orchestrator/request_validation.py
[0855] tldw_Server_API/app/core/Chat/orchestrator/stream_execution.py
[0856] tldw_Server_API/app/core/Chat/persistence_service.py
[0857] tldw_Server_API/app/core/Chat/prompt_cost_envelope.py
[0858] tldw_Server_API/app/core/Chat/prompt_cost_guardrails.py
[0859] tldw_Server_API/app/core/Chat/prompt_template_manager.py
[0860] tldw_Server_API/app/core/Chat/provider_manager.py
[0861] tldw_Server_API/app/core/Chat/rate_limiter.py
[0862] tldw_Server_API/app/core/Chat/request_queue.py
[0863] tldw_Server_API/app/core/Chat/response_processor.py
[0864] tldw_Server_API/app/core/Chat/run_first_presentation.py
[0865] tldw_Server_API/app/core/Chat/streaming_pipeline.py
[0866] tldw_Server_API/app/core/Chat/streaming_utils.py
[0867] tldw_Server_API/app/core/Chat/tool_auto_exec.py
[0868] tldw_Server_API/app/core/Chat/tool_execution_service.py
[0869] tldw_Server_API/app/core/Chat/validate_dictionary.py
```

### core/Chat_Workflows

```text
[0870] tldw_Server_API/app/core/Chat_Workflows/__init__.py
[0871] tldw_Server_API/app/core/Chat_Workflows/dialogue_orchestrator.py
[0872] tldw_Server_API/app/core/Chat_Workflows/question_renderer.py
[0873] tldw_Server_API/app/core/Chat_Workflows/service.py
```

### core/Chatbooks

```text
[0874] tldw_Server_API/app/core/Chatbooks/__init__.py
[0875] tldw_Server_API/app/core/Chatbooks/chatbook_format_v1_1.py
[0876] tldw_Server_API/app/core/Chatbooks/chatbook_models.py
[0877] tldw_Server_API/app/core/Chatbooks/chatbook_service.py
[0878] tldw_Server_API/app/core/Chatbooks/chatbook_validators.py
[0879] tldw_Server_API/app/core/Chatbooks/exceptions.py
[0880] tldw_Server_API/app/core/Chatbooks/import_adapters/__init__.py
[0881] tldw_Server_API/app/core/Chatbooks/import_adapters/openwebui.py
[0882] tldw_Server_API/app/core/Chatbooks/import_adapters/openwebui_db.py
[0883] tldw_Server_API/app/core/Chatbooks/jobs_adapter.py
[0884] tldw_Server_API/app/core/Chatbooks/openwebui_folders.py
[0885] tldw_Server_API/app/core/Chatbooks/openwebui_hydration.py
[0886] tldw_Server_API/app/core/Chatbooks/openwebui_hydration_jobs.py
[0887] tldw_Server_API/app/core/Chatbooks/quota_manager.py
[0888] tldw_Server_API/app/core/Chatbooks/services/__init__.py
[0889] tldw_Server_API/app/core/Chatbooks/services/jobs_worker.py
```

### core/LLM_Calls

```text
[1495] tldw_Server_API/app/core/LLM_Calls/Local_Summarization_Lib.py
[1496] tldw_Server_API/app/core/LLM_Calls/Summarization_General_Lib.py
[1497] tldw_Server_API/app/core/LLM_Calls/__init__.py
[1498] tldw_Server_API/app/core/LLM_Calls/adapter_registry.py
[1499] tldw_Server_API/app/core/LLM_Calls/adapter_utils.py
[1500] tldw_Server_API/app/core/LLM_Calls/anthropic_messages.py
[1501] tldw_Server_API/app/core/LLM_Calls/cache_intents.py
[1502] tldw_Server_API/app/core/LLM_Calls/capability_registry.py
[1503] tldw_Server_API/app/core/LLM_Calls/chat_calls.py
[1504] tldw_Server_API/app/core/LLM_Calls/context_builders/__init__.py
[1505] tldw_Server_API/app/core/LLM_Calls/context_builders/personal_context.py
[1506] tldw_Server_API/app/core/LLM_Calls/deprecation.py
[1507] tldw_Server_API/app/core/LLM_Calls/embeddings_adapter_registry.py
[1508] tldw_Server_API/app/core/LLM_Calls/error_utils.py
[1509] tldw_Server_API/app/core/LLM_Calls/extra_body_compat_catalog.py
[1510] tldw_Server_API/app/core/LLM_Calls/http_helpers.py
[1511] tldw_Server_API/app/core/LLM_Calls/huggingface_api.py
[1512] tldw_Server_API/app/core/LLM_Calls/llamacpp_request_extensions.py
[1513] tldw_Server_API/app/core/LLM_Calls/local_cache_diagnostics.py
[1514] tldw_Server_API/app/core/LLM_Calls/openrouter_model_inventory.py
[1515] tldw_Server_API/app/core/LLM_Calls/payload_utils.py
[1516] tldw_Server_API/app/core/LLM_Calls/provider_metadata.py
[1517] tldw_Server_API/app/core/LLM_Calls/providers/__init__.py
[1518] tldw_Server_API/app/core/LLM_Calls/providers/anthropic_adapter.py
[1519] tldw_Server_API/app/core/LLM_Calls/providers/base.py
[1520] tldw_Server_API/app/core/LLM_Calls/providers/bedrock_adapter.py
[1521] tldw_Server_API/app/core/LLM_Calls/providers/cohere_adapter.py
[1522] tldw_Server_API/app/core/LLM_Calls/providers/custom_openai_adapter.py
[1523] tldw_Server_API/app/core/LLM_Calls/providers/deepseek_adapter.py
[1524] tldw_Server_API/app/core/LLM_Calls/providers/google_adapter.py
[1525] tldw_Server_API/app/core/LLM_Calls/providers/google_embeddings_adapter.py
[1526] tldw_Server_API/app/core/LLM_Calls/providers/groq_adapter.py
[1527] tldw_Server_API/app/core/LLM_Calls/providers/huggingface_adapter.py
[1528] tldw_Server_API/app/core/LLM_Calls/providers/huggingface_embeddings_adapter.py
[1529] tldw_Server_API/app/core/LLM_Calls/providers/local_adapters.py
[1530] tldw_Server_API/app/core/LLM_Calls/providers/mistral_adapter.py
[1531] tldw_Server_API/app/core/LLM_Calls/providers/mlx_model_discovery.py
[1532] tldw_Server_API/app/core/LLM_Calls/providers/mlx_provider.py
[1533] tldw_Server_API/app/core/LLM_Calls/providers/moonshot_adapter.py
[1534] tldw_Server_API/app/core/LLM_Calls/providers/openai_adapter.py
[1535] tldw_Server_API/app/core/LLM_Calls/providers/openai_embeddings_adapter.py
[1536] tldw_Server_API/app/core/LLM_Calls/providers/openrouter_adapter.py
[1537] tldw_Server_API/app/core/LLM_Calls/providers/qwen_adapter.py
[1538] tldw_Server_API/app/core/LLM_Calls/providers/zai_adapter.py
[1539] tldw_Server_API/app/core/LLM_Calls/routing/__init__.py
[1540] tldw_Server_API/app/core/LLM_Calls/routing/accounting.py
[1541] tldw_Server_API/app/core/LLM_Calls/routing/candidate_pool.py
[1542] tldw_Server_API/app/core/LLM_Calls/routing/decision_store.py
[1543] tldw_Server_API/app/core/LLM_Calls/routing/llm_router.py
[1544] tldw_Server_API/app/core/LLM_Calls/routing/metadata.py
[1545] tldw_Server_API/app/core/LLM_Calls/routing/models.py
[1546] tldw_Server_API/app/core/LLM_Calls/routing/policy.py
[1547] tldw_Server_API/app/core/LLM_Calls/routing/rules_router.py
[1548] tldw_Server_API/app/core/LLM_Calls/routing/runtime.py
[1549] tldw_Server_API/app/core/LLM_Calls/routing/service.py
[1550] tldw_Server_API/app/core/LLM_Calls/sse.py
[1551] tldw_Server_API/app/core/LLM_Calls/streaming.py
[1552] tldw_Server_API/app/core/LLM_Calls/structured_generation.py
[1553] tldw_Server_API/app/core/LLM_Calls/structured_output.py
[1554] tldw_Server_API/app/core/LLM_Calls/tokenizer_resolver.py
```

### core/Local_LLM

```text
[1555] tldw_Server_API/app/core/Local_LLM/Huggingface_Handler.py
[1556] tldw_Server_API/app/core/Local_LLM/LLM_Base_Handler.py
[1557] tldw_Server_API/app/core/Local_LLM/LLM_Inference_Exceptions.py
[1558] tldw_Server_API/app/core/Local_LLM/LLM_Inference_Manager.py
[1559] tldw_Server_API/app/core/Local_LLM/LLM_Inference_Schemas.py
[1560] tldw_Server_API/app/core/Local_LLM/LlamaCpp_Handler.py
[1561] tldw_Server_API/app/core/Local_LLM/Llamafile_Handler.py
[1562] tldw_Server_API/app/core/Local_LLM/Ollama_Handler.py
[1563] tldw_Server_API/app/core/Local_LLM/__init__.py
[1564] tldw_Server_API/app/core/Local_LLM/handler_utils.py
[1565] tldw_Server_API/app/core/Local_LLM/http_utils.py
[1566] tldw_Server_API/app/core/Local_LLM/llamacpp_acquisition_jobs.py
[1567] tldw_Server_API/app/core/Local_LLM/llamacpp_acquisition_service.py
[1568] tldw_Server_API/app/core/Local_LLM/llamacpp_config_lock.py
[1569] tldw_Server_API/app/core/Local_LLM/llamacpp_config_service.py
[1570] tldw_Server_API/app/core/Local_LLM/llamacpp_hardware_service.py
[1571] tldw_Server_API/app/core/Local_LLM/llamacpp_inventory_service.py
[1572] tldw_Server_API/app/core/Local_LLM/llamacpp_process_runner.py
[1573] tldw_Server_API/app/core/Local_LLM/llamacpp_profile_capabilities.py
[1574] tldw_Server_API/app/core/Local_LLM/llamacpp_profile_store.py
[1575] tldw_Server_API/app/core/Local_LLM/llamacpp_provider_service.py
[1576] tldw_Server_API/app/core/Local_LLM/llamacpp_runtime_models.py
[1577] tldw_Server_API/app/core/Local_LLM/llamacpp_runtime_reconciler.py
[1578] tldw_Server_API/app/core/Local_LLM/llamacpp_supervisor_service.py
```

### core/Persona

```text
[1723] tldw_Server_API/app/core/Persona/__init__.py
[1724] tldw_Server_API/app/core/Persona/archetype_loader.py
[1725] tldw_Server_API/app/core/Persona/buddy.py
[1726] tldw_Server_API/app/core/Persona/connections.py
[1727] tldw_Server_API/app/core/Persona/dialogue_tree.py
[1728] tldw_Server_API/app/core/Persona/dialogue_tree_context.py
[1729] tldw_Server_API/app/core/Persona/dialogue_tree_pruners.py
[1730] tldw_Server_API/app/core/Persona/dialogue_tree_scorers.py
[1731] tldw_Server_API/app/core/Persona/dialogue_tree_traces.py
[1732] tldw_Server_API/app/core/Persona/exemplar_eval_harness.py
[1733] tldw_Server_API/app/core/Persona/exemplar_ingestion.py
[1734] tldw_Server_API/app/core/Persona/exemplar_prompt_assembly.py
[1735] tldw_Server_API/app/core/Persona/exemplar_retrieval.py
[1736] tldw_Server_API/app/core/Persona/exemplar_runtime.py
[1737] tldw_Server_API/app/core/Persona/exemplar_turn_classifier.py
[1738] tldw_Server_API/app/core/Persona/live_control.py
[1739] tldw_Server_API/app/core/Persona/memory_integration.py
[1740] tldw_Server_API/app/core/Persona/policy_evaluator.py
[1741] tldw_Server_API/app/core/Persona/robustness_eval.py
[1742] tldw_Server_API/app/core/Persona/runtime_explorer.py
[1743] tldw_Server_API/app/core/Persona/session_manager.py
[1744] tldw_Server_API/app/core/Persona/session_materialization.py
[1745] tldw_Server_API/app/core/Persona/visual_asset_constraints.py
[1746] tldw_Server_API/app/core/Persona/visual_candidate_provenance.py
[1747] tldw_Server_API/app/core/Persona/visual_generation_recipes.py
[1748] tldw_Server_API/app/core/Persona/visual_import_preview_validators.py
[1749] tldw_Server_API/app/core/Persona/visual_jobs.py
[1750] tldw_Server_API/app/core/Persona/visual_jobs_worker.py
[1751] tldw_Server_API/app/core/Persona/visual_library_service.py
[1752] tldw_Server_API/app/core/Persona/visual_manifest_assets.py
[1753] tldw_Server_API/app/core/Persona/visual_portability/__init__.py
[1754] tldw_Server_API/app/core/Persona/visual_portability/archive.py
[1755] tldw_Server_API/app/core/Persona/visual_portability/codex_pet.py
[1756] tldw_Server_API/app/core/Persona/visual_portability/commit_eligibility.py
[1757] tldw_Server_API/app/core/Persona/visual_portability/constants.py
[1758] tldw_Server_API/app/core/Persona/visual_portability/exporter.py
[1759] tldw_Server_API/app/core/Persona/visual_portability/fingerprints.py
[1760] tldw_Server_API/app/core/Persona/visual_portability/importer.py
[1761] tldw_Server_API/app/core/Persona/visual_portability/models.py
[1762] tldw_Server_API/app/core/Persona/visual_portability/preview.py
[1763] tldw_Server_API/app/core/Persona/visual_portability/provider_archive_retrieval.py
[1764] tldw_Server_API/app/core/Persona/visual_portability/provider_envelope.py
[1765] tldw_Server_API/app/core/Persona/visual_renderer_capabilities.py
[1766] tldw_Server_API/app/core/Persona/visual_service.py
[1767] tldw_Server_API/app/core/Persona/visual_starter_catalog.py
[1768] tldw_Server_API/app/core/Persona/visual_starter_fixtures.py
[1769] tldw_Server_API/app/core/Persona/visual_starter_recipe_taxonomy.py
[1770] tldw_Server_API/app/core/Persona/visuals.py
```

### core/Personalization

```text
[1771] tldw_Server_API/app/core/Personalization/__init__.py
[1772] tldw_Server_API/app/core/Personalization/companion_activity.py
[1773] tldw_Server_API/app/core/Personalization/companion_context.py
[1774] tldw_Server_API/app/core/Personalization/companion_derivations.py
[1775] tldw_Server_API/app/core/Personalization/companion_followups.py
[1776] tldw_Server_API/app/core/Personalization/companion_lifecycle.py
[1777] tldw_Server_API/app/core/Personalization/companion_proactive.py
[1778] tldw_Server_API/app/core/Personalization/companion_reflection_jobs.py
[1779] tldw_Server_API/app/core/Personalization/companion_reflection_jobs_worker.py
[1780] tldw_Server_API/app/core/Personalization/companion_relevance.py
[1781] tldw_Server_API/app/core/Personalization/companion_user_ids.py
```

### core/Prompt_Management

```text
[1789] tldw_Server_API/app/core/Prompt_Management/Prompt_Engineering.py
[1790] tldw_Server_API/app/core/Prompt_Management/Prompts_Interop.py
[1791] tldw_Server_API/app/core/Prompt_Management/__init__.py
[1792] tldw_Server_API/app/core/Prompt_Management/prompt_studio/__init__.py
[1793] tldw_Server_API/app/core/Prompt_Management/prompt_studio/auth_permissions.py
[1794] tldw_Server_API/app/core/Prompt_Management/prompt_studio/bootstrap_manager.py
[1795] tldw_Server_API/app/core/Prompt_Management/prompt_studio/evaluation_manager.py
[1796] tldw_Server_API/app/core/Prompt_Management/prompt_studio/evaluation_metrics.py
[1797] tldw_Server_API/app/core/Prompt_Management/prompt_studio/evaluation_reports.py
[1798] tldw_Server_API/app/core/Prompt_Management/prompt_studio/event_broadcaster.py
[1799] tldw_Server_API/app/core/Prompt_Management/prompt_studio/job_processor.py
[1800] tldw_Server_API/app/core/Prompt_Management/prompt_studio/job_types.py
[1801] tldw_Server_API/app/core/Prompt_Management/prompt_studio/jobs_adapter.py
[1802] tldw_Server_API/app/core/Prompt_Management/prompt_studio/mcts_optimizer.py
[1803] tldw_Server_API/app/core/Prompt_Management/prompt_studio/monitoring.py
[1804] tldw_Server_API/app/core/Prompt_Management/prompt_studio/optimization_engine.py
[1805] tldw_Server_API/app/core/Prompt_Management/prompt_studio/optimization_strategies.py
[1806] tldw_Server_API/app/core/Prompt_Management/prompt_studio/program_evaluator.py
[1807] tldw_Server_API/app/core/Prompt_Management/prompt_studio/prompt_decomposer.py
[1808] tldw_Server_API/app/core/Prompt_Management/prompt_studio/prompt_executor.py
[1809] tldw_Server_API/app/core/Prompt_Management/prompt_studio/prompt_generator.py
[1810] tldw_Server_API/app/core/Prompt_Management/prompt_studio/prompt_improver.py
[1811] tldw_Server_API/app/core/Prompt_Management/prompt_studio/prompt_quality.py
[1812] tldw_Server_API/app/core/Prompt_Management/prompt_studio/quota_config.py
[1813] tldw_Server_API/app/core/Prompt_Management/prompt_studio/services/__init__.py
[1814] tldw_Server_API/app/core/Prompt_Management/prompt_studio/services/jobs_worker.py
[1815] tldw_Server_API/app/core/Prompt_Management/prompt_studio/test_case_generator.py
[1816] tldw_Server_API/app/core/Prompt_Management/prompt_studio/test_case_io.py
[1817] tldw_Server_API/app/core/Prompt_Management/prompt_studio/test_case_manager.py
[1818] tldw_Server_API/app/core/Prompt_Management/prompt_studio/test_runner.py
[1819] tldw_Server_API/app/core/Prompt_Management/prompt_studio/types_common.py
[1820] tldw_Server_API/app/core/Prompt_Management/structured_prompts/__init__.py
[1821] tldw_Server_API/app/core/Prompt_Management/structured_prompts/assembler.py
[1822] tldw_Server_API/app/core/Prompt_Management/structured_prompts/conversion.py
[1823] tldw_Server_API/app/core/Prompt_Management/structured_prompts/legacy_renderer.py
[1824] tldw_Server_API/app/core/Prompt_Management/structured_prompts/models.py
[1825] tldw_Server_API/app/core/Prompt_Management/structured_prompts/validator.py
```

### services and workers

```text
[2579] tldw_Server_API/app/services/chatbooks_cleanup_service.py
[2582] tldw_Server_API/app/services/companion_reflection_scheduler.py
[2613] tldw_Server_API/app/services/llamacpp_acquisition_jobs_worker.py
[2614] tldw_Server_API/app/services/llm_usage_aggregator.py
[2641] tldw_Server_API/app/services/personalization_consolidation.py
```

### v1/API_Deps

```text
[0168] tldw_Server_API/app/api/v1/API_Deps/ChaCha_Notes_DB_Deps.py
[0172] tldw_Server_API/app/api/v1/API_Deps/Prompts_DB_Deps.py
[0180] tldw_Server_API/app/api/v1/API_Deps/chat_documents_deps.py
[0181] tldw_Server_API/app/api/v1/API_Deps/chat_workflows_deps.py
[0187] tldw_Server_API/app/api/v1/API_Deps/llm_routing_deps.py
[0193] tldw_Server_API/app/api/v1/API_Deps/personalization_deps.py
[0194] tldw_Server_API/app/api/v1/API_Deps/prompt_studio_deps.py
```

### v1/endpoints

```text
[0260] tldw_Server_API/app/api/v1/endpoints/character_chat_sessions.py
[0261] tldw_Server_API/app/api/v1/endpoints/character_memory.py
[0262] tldw_Server_API/app/api/v1/endpoints/character_messages.py
[0263] tldw_Server_API/app/api/v1/endpoints/characters_endpoint.py
[0264] tldw_Server_API/app/api/v1/endpoints/chat.py
[0265] tldw_Server_API/app/api/v1/endpoints/chat_dictionaries.py
[0266] tldw_Server_API/app/api/v1/endpoints/chat_documents.py
[0267] tldw_Server_API/app/api/v1/endpoints/chat_grammars.py
[0268] tldw_Server_API/app/api/v1/endpoints/chat_loop.py
[0269] tldw_Server_API/app/api/v1/endpoints/chat_workflows.py
[0270] tldw_Server_API/app/api/v1/endpoints/chatbooks.py
[0276] tldw_Server_API/app/api/v1/endpoints/companion.py
[0319] tldw_Server_API/app/api/v1/endpoints/llamacpp.py
[0320] tldw_Server_API/app/api/v1/endpoints/llm_providers.py
[0358] tldw_Server_API/app/api/v1/endpoints/messages.py
[0360] tldw_Server_API/app/api/v1/endpoints/mlx.py
[0373] tldw_Server_API/app/api/v1/endpoints/persona.py
[0374] tldw_Server_API/app/api/v1/endpoints/personalization.py
[0376] tldw_Server_API/app/api/v1/endpoints/prompt_studio/__init__.py
[0377] tldw_Server_API/app/api/v1/endpoints/prompt_studio/prompt_studio_evaluations.py
[0378] tldw_Server_API/app/api/v1/endpoints/prompt_studio/prompt_studio_optimization.py
[0379] tldw_Server_API/app/api/v1/endpoints/prompt_studio/prompt_studio_projects.py
[0380] tldw_Server_API/app/api/v1/endpoints/prompt_studio/prompt_studio_prompts.py
[0381] tldw_Server_API/app/api/v1/endpoints/prompt_studio/prompt_studio_status.py
[0382] tldw_Server_API/app/api/v1/endpoints/prompt_studio/prompt_studio_test_cases.py
[0383] tldw_Server_API/app/api/v1/endpoints/prompt_studio/prompt_studio_websocket.py
[0384] tldw_Server_API/app/api/v1/endpoints/prompts.py
```

### v1/schemas

```text
[0476] tldw_Server_API/app/api/v1/schemas/character_memory_schemas.py
[0477] tldw_Server_API/app/api/v1/schemas/character_schemas.py
[0478] tldw_Server_API/app/api/v1/schemas/chat_commands_schemas.py
[0479] tldw_Server_API/app/api/v1/schemas/chat_conversation_schemas.py
[0480] tldw_Server_API/app/api/v1/schemas/chat_dictionary_schemas.py
[0481] tldw_Server_API/app/api/v1/schemas/chat_grammar_schemas.py
[0482] tldw_Server_API/app/api/v1/schemas/chat_knowledge_schemas.py
[0483] tldw_Server_API/app/api/v1/schemas/chat_loop_schemas.py
[0484] tldw_Server_API/app/api/v1/schemas/chat_request_schemas.py
[0485] tldw_Server_API/app/api/v1/schemas/chat_session_schemas.py
[0486] tldw_Server_API/app/api/v1/schemas/chat_validators.py
[0487] tldw_Server_API/app/api/v1/schemas/chat_workflows.py
[0488] tldw_Server_API/app/api/v1/schemas/chatbook_schemas.py
[0494] tldw_Server_API/app/api/v1/schemas/companion.py
[0521] tldw_Server_API/app/api/v1/schemas/llamacpp_admin_schemas.py
[0522] tldw_Server_API/app/api/v1/schemas/llamacpp_schemas.py
[0530] tldw_Server_API/app/api/v1/schemas/mlx.py
[0545] tldw_Server_API/app/api/v1/schemas/persona.py
[0546] tldw_Server_API/app/api/v1/schemas/personalization.py
[0548] tldw_Server_API/app/api/v1/schemas/prompt_schemas.py
[0549] tldw_Server_API/app/api/v1/schemas/prompt_studio_base.py
[0550] tldw_Server_API/app/api/v1/schemas/prompt_studio_optimization.py
[0551] tldw_Server_API/app/api/v1/schemas/prompt_studio_optimization_requests.py
[0552] tldw_Server_API/app/api/v1/schemas/prompt_studio_project.py
[0553] tldw_Server_API/app/api/v1/schemas/prompt_studio_schemas.py
[0554] tldw_Server_API/app/api/v1/schemas/prompt_studio_test.py
```


## Database, storage and files (274)

### DB_Management/backends

```text
[1022] tldw_Server_API/app/core/DB_Management/backends/__init__.py
[1023] tldw_Server_API/app/core/DB_Management/backends/base.py
[1024] tldw_Server_API/app/core/DB_Management/backends/factory.py
[1025] tldw_Server_API/app/core/DB_Management/backends/fts_translator.py
[1026] tldw_Server_API/app/core/DB_Management/backends/pg_rls_policies.py
[1027] tldw_Server_API/app/core/DB_Management/backends/postgresql_backend.py
[1028] tldw_Server_API/app/core/DB_Management/backends/query_utils.py
[1029] tldw_Server_API/app/core/DB_Management/backends/sqlite_backend.py
```

### DB_Management/chacha

```text
[1030] tldw_Server_API/app/core/DB_Management/chacha/__init__.py
[1031] tldw_Server_API/app/core/DB_Management/chacha/character_store.py
[1032] tldw_Server_API/app/core/DB_Management/chacha/conversation_store.py
[1033] tldw_Server_API/app/core/DB_Management/chacha/exemplar_normalization.py
[1034] tldw_Server_API/app/core/DB_Management/chacha/keyword_store.py
[1035] tldw_Server_API/app/core/DB_Management/chacha/message_store.py
[1036] tldw_Server_API/app/core/DB_Management/chacha/note_store.py
[1037] tldw_Server_API/app/core/DB_Management/chacha/persona_state_store.py
[1038] tldw_Server_API/app/core/DB_Management/chacha/runtime.py
[1039] tldw_Server_API/app/core/DB_Management/chacha/task_store.py
```

### DB_Management/codegraph

```text
[1040] tldw_Server_API/app/core/DB_Management/codegraph/__init__.py
[1041] tldw_Server_API/app/core/DB_Management/codegraph/repository.py
[1042] tldw_Server_API/app/core/DB_Management/codegraph/schema.sql
```

### DB_Management/media_db

```text
[1050] tldw_Server_API/app/core/DB_Management/media_db/__init__.py
[1051] tldw_Server_API/app/core/DB_Management/media_db/api.py
[1052] tldw_Server_API/app/core/DB_Management/media_db/constants.py
[1053] tldw_Server_API/app/core/DB_Management/media_db/dedupe_urls.py
[1054] tldw_Server_API/app/core/DB_Management/media_db/errors.py
[1055] tldw_Server_API/app/core/DB_Management/media_db/legacy_backup.py
[1056] tldw_Server_API/app/core/DB_Management/media_db/legacy_content_queries.py
[1057] tldw_Server_API/app/core/DB_Management/media_db/legacy_document_artifacts.py
[1058] tldw_Server_API/app/core/DB_Management/media_db/legacy_identifiers.py
[1059] tldw_Server_API/app/core/DB_Management/media_db/legacy_maintenance.py
[1060] tldw_Server_API/app/core/DB_Management/media_db/legacy_reads.py
[1061] tldw_Server_API/app/core/DB_Management/media_db/legacy_state.py
[1062] tldw_Server_API/app/core/DB_Management/media_db/legacy_transcripts.py
[1063] tldw_Server_API/app/core/DB_Management/media_db/legacy_wrappers.py
[1064] tldw_Server_API/app/core/DB_Management/media_db/media_database.py
[1065] tldw_Server_API/app/core/DB_Management/media_db/media_database_impl.py
[1066] tldw_Server_API/app/core/DB_Management/media_db/native_class.py
[1067] tldw_Server_API/app/core/DB_Management/media_db/repositories/__init__.py
[1068] tldw_Server_API/app/core/DB_Management/media_db/repositories/chunks_repository.py
[1069] tldw_Server_API/app/core/DB_Management/media_db/repositories/document_versions_repository.py
[1070] tldw_Server_API/app/core/DB_Management/media_db/repositories/document_workspace_repository.py
[1071] tldw_Server_API/app/core/DB_Management/media_db/repositories/keywords_repository.py
[1072] tldw_Server_API/app/core/DB_Management/media_db/repositories/media_files_repository.py
[1073] tldw_Server_API/app/core/DB_Management/media_db/repositories/media_lookup_repository.py
[1074] tldw_Server_API/app/core/DB_Management/media_db/repositories/media_repository.py
[1075] tldw_Server_API/app/core/DB_Management/media_db/repositories/media_search_repository.py
[1076] tldw_Server_API/app/core/DB_Management/media_db/runtime/__init__.py
[1077] tldw_Server_API/app/core/DB_Management/media_db/runtime/audio_preset_ops.py
[1078] tldw_Server_API/app/core/DB_Management/media_db/runtime/backend_prepare_ops.py
[1079] tldw_Server_API/app/core/DB_Management/media_db/runtime/backend_resolution.py
[1080] tldw_Server_API/app/core/DB_Management/media_db/runtime/backup_ops.py
[1081] tldw_Server_API/app/core/DB_Management/media_db/runtime/bootstrap_lifecycle_ops.py
[1082] tldw_Server_API/app/core/DB_Management/media_db/runtime/chunk_batch_ops.py
[1083] tldw_Server_API/app/core/DB_Management/media_db/runtime/chunk_fts_ops.py
[1084] tldw_Server_API/app/core/DB_Management/media_db/runtime/chunk_ops.py
[1085] tldw_Server_API/app/core/DB_Management/media_db/runtime/chunk_template_ops.py
[1086] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_analytics_export_ops.py
[1087] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_cluster_aggregate_ops.py
[1088] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_cluster_assignment_rebuild_ops.py
[1089] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_cluster_exact_rebuild_ops.py
[1090] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_cluster_ops.py
[1091] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_fts_ops.py
[1092] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_list_ops.py
[1093] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_monitoring_alert_ops.py
[1094] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_monitoring_config_ops.py
[1095] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_monitoring_event_ops.py
[1096] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_monitoring_health_ops.py
[1097] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_monitoring_migration_ops.py
[1098] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_monitoring_settings_ops.py
[1099] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_notification_ops.py
[1100] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_read_ops.py
[1101] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_review_metrics_ops.py
[1102] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_review_read_ops.py
[1103] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_review_rule_ops.py
[1104] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_search_ops.py
[1105] tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_write_ops.py
[1106] tldw_Server_API/app/core/DB_Management/media_db/runtime/collections.py
[1107] tldw_Server_API/app/core/DB_Management/media_db/runtime/connection_lifecycle.py
[1108] tldw_Server_API/app/core/DB_Management/media_db/runtime/data_table_child_ops.py
[1109] tldw_Server_API/app/core/DB_Management/media_db/runtime/data_table_generation_ops.py
[1110] tldw_Server_API/app/core/DB_Management/media_db/runtime/data_table_helper_ops.py
[1111] tldw_Server_API/app/core/DB_Management/media_db/runtime/data_table_metadata_ops.py
[1112] tldw_Server_API/app/core/DB_Management/media_db/runtime/data_table_replace_ops.py
[1113] tldw_Server_API/app/core/DB_Management/media_db/runtime/defaults.py
[1114] tldw_Server_API/app/core/DB_Management/media_db/runtime/document_keyword_ops.py
[1115] tldw_Server_API/app/core/DB_Management/media_db/runtime/document_version_rollback_ops.py
[1116] tldw_Server_API/app/core/DB_Management/media_db/runtime/email_backfill_ops.py
[1117] tldw_Server_API/app/core/DB_Management/media_db/runtime/email_graph_persistence_ops.py
[1118] tldw_Server_API/app/core/DB_Management/media_db/runtime/email_message_mutation_ops.py
[1119] tldw_Server_API/app/core/DB_Management/media_db/runtime/email_query_ops.py
[1120] tldw_Server_API/app/core/DB_Management/media_db/runtime/email_retention_ops.py
[1121] tldw_Server_API/app/core/DB_Management/media_db/runtime/email_state_ops.py
[1122] tldw_Server_API/app/core/DB_Management/media_db/runtime/execution.py
[1123] tldw_Server_API/app/core/DB_Management/media_db/runtime/execution_ops.py
[1124] tldw_Server_API/app/core/DB_Management/media_db/runtime/factory.py
[1125] tldw_Server_API/app/core/DB_Management/media_db/runtime/fts_ops.py
[1126] tldw_Server_API/app/core/DB_Management/media_db/runtime/keyword_access_ops.py
[1127] tldw_Server_API/app/core/DB_Management/media_db/runtime/media_class.py
[1128] tldw_Server_API/app/core/DB_Management/media_db/runtime/media_entrypoint_ops.py
[1129] tldw_Server_API/app/core/DB_Management/media_db/runtime/media_file_ops.py
[1130] tldw_Server_API/app/core/DB_Management/media_db/runtime/media_item_update_ops.py
[1131] tldw_Server_API/app/core/DB_Management/media_db/runtime/media_lifecycle_ops.py
[1132] tldw_Server_API/app/core/DB_Management/media_db/runtime/noncritical.py
[1133] tldw_Server_API/app/core/DB_Management/media_db/runtime/query_ops.py
[1134] tldw_Server_API/app/core/DB_Management/media_db/runtime/query_utility_ops.py
[1135] tldw_Server_API/app/core/DB_Management/media_db/runtime/rows.py
[1136] tldw_Server_API/app/core/DB_Management/media_db/runtime/safe_metadata_search_ops.py
[1137] tldw_Server_API/app/core/DB_Management/media_db/runtime/scope_resolution_ops.py
[1138] tldw_Server_API/app/core/DB_Management/media_db/runtime/session.py
[1139] tldw_Server_API/app/core/DB_Management/media_db/runtime/sqlite_bootstrap.py
[1140] tldw_Server_API/app/core/DB_Management/media_db/runtime/state_ops.py
[1141] tldw_Server_API/app/core/DB_Management/media_db/runtime/structure_index_ops.py
[1142] tldw_Server_API/app/core/DB_Management/media_db/runtime/sync_log_ops.py
[1143] tldw_Server_API/app/core/DB_Management/media_db/runtime/sync_utility_ops.py
[1144] tldw_Server_API/app/core/DB_Management/media_db/runtime/synced_document_update_ops.py
[1145] tldw_Server_API/app/core/DB_Management/media_db/runtime/template_structure_ops.py
[1146] tldw_Server_API/app/core/DB_Management/media_db/runtime/tts_history_ops.py
[1147] tldw_Server_API/app/core/DB_Management/media_db/runtime/unvectorized_chunk_reads.py
[1148] tldw_Server_API/app/core/DB_Management/media_db/runtime/validation.py
[1149] tldw_Server_API/app/core/DB_Management/media_db/runtime/visual_document_ops.py
[1150] tldw_Server_API/app/core/DB_Management/media_db/schema/__init__.py
[1151] tldw_Server_API/app/core/DB_Management/media_db/schema/backends/__init__.py
[1152] tldw_Server_API/app/core/DB_Management/media_db/schema/backends/postgres.py
[1153] tldw_Server_API/app/core/DB_Management/media_db/schema/backends/postgres_helpers.py
[1154] tldw_Server_API/app/core/DB_Management/media_db/schema/backends/sqlite.py
[1155] tldw_Server_API/app/core/DB_Management/media_db/schema/backends/sqlite_helpers.py
[1156] tldw_Server_API/app/core/DB_Management/media_db/schema/bootstrap.py
[1157] tldw_Server_API/app/core/DB_Management/media_db/schema/document_workspace_schema.py
[1158] tldw_Server_API/app/core/DB_Management/media_db/schema/email_schema_structures.py
[1159] tldw_Server_API/app/core/DB_Management/media_db/schema/features/__init__.py
[1160] tldw_Server_API/app/core/DB_Management/media_db/schema/features/core_media.py
[1161] tldw_Server_API/app/core/DB_Management/media_db/schema/features/fts.py
[1162] tldw_Server_API/app/core/DB_Management/media_db/schema/features/policies.py
[1163] tldw_Server_API/app/core/DB_Management/media_db/schema/features/postgres_rls.py
[1164] tldw_Server_API/app/core/DB_Management/media_db/schema/fts_structures.py
[1165] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/__init__.py
[1166] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_claims.py
[1167] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_collections.py
[1168] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_data_tables.py
[1169] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_early_schema.py
[1170] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_email_schema.py
[1171] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_fts_rls.py
[1172] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_mediafiles.py
[1173] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_sequence_sync.py
[1174] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_source_hash.py
[1175] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_structure_visual_indexes.py
[1176] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_transcript_run_history.py
[1177] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_tts_history.py
[1178] tldw_Server_API/app/core/DB_Management/media_db/schema/migration_bodies/postgres_visibility_owner.py
[1179] tldw_Server_API/app/core/DB_Management/media_db/schema/migrations.py
[1180] tldw_Server_API/app/core/DB_Management/media_db/schema/postgres_audio_preset_structures.py
[1181] tldw_Server_API/app/core/DB_Management/media_db/schema/postgres_claims_collection_structures.py
[1182] tldw_Server_API/app/core/DB_Management/media_db/schema/postgres_data_table_structures.py
[1183] tldw_Server_API/app/core/DB_Management/media_db/schema/postgres_schema_version.py
[1184] tldw_Server_API/app/core/DB_Management/media_db/schema/postgres_sequence_maintenance.py
[1185] tldw_Server_API/app/core/DB_Management/media_db/schema/postgres_sqlite_conversion.py
[1186] tldw_Server_API/app/core/DB_Management/media_db/schema/postgres_tts_source_hash_structures.py
[1187] tldw_Server_API/app/core/DB_Management/media_db/schema/sqlite_claims_extensions.py
[1188] tldw_Server_API/app/core/DB_Management/media_db/schema/sqlite_post_core_structures.py
[1189] tldw_Server_API/app/core/DB_Management/media_db/schema/sqlite_schema_version.py
[1190] tldw_Server_API/app/core/DB_Management/media_db/services/__init__.py
[1191] tldw_Server_API/app/core/DB_Management/media_db/services/media_details_service.py
```

### DB_Management/migrations

```text
[1195] tldw_Server_API/app/core/DB_Management/migrations/001_prompt_studio_schema.sql
[1196] tldw_Server_API/app/core/DB_Management/migrations/002_prompt_studio_indexes.sql
[1197] tldw_Server_API/app/core/DB_Management/migrations/003_prompt_studio_iterations.sql
[1198] tldw_Server_API/app/core/DB_Management/migrations/003_prompt_studio_triggers.sql
[1199] tldw_Server_API/app/core/DB_Management/migrations/004_prompt_studio_fts.sql
[1200] tldw_Server_API/app/core/DB_Management/migrations/005_add_chunking_templates.sql
[1201] tldw_Server_API/app/core/DB_Management/migrations/006_prompt_studio_structured_prompts.sql
[1202] tldw_Server_API/app/core/DB_Management/migrations/023_transcript_run_history.sql
```

### DB_Management/shared and domain stores

```text
[0980] tldw_Server_API/app/core/DB_Management/ACP_Audit_DB.py
[0981] tldw_Server_API/app/core/DB_Management/ACP_Sessions_DB.py
[0982] tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py
[0983] tldw_Server_API/app/core/DB_Management/ChatWorkflows_DB.py
[0984] tldw_Server_API/app/core/DB_Management/Circuit_Breaker_Registry_DB.py
[0985] tldw_Server_API/app/core/DB_Management/Collections_DB.py
[0986] tldw_Server_API/app/core/DB_Management/Connectors_DB.py
[0987] tldw_Server_API/app/core/DB_Management/DB_Backups.py
[0988] tldw_Server_API/app/core/DB_Management/DB_Manager.py
[0989] tldw_Server_API/app/core/DB_Management/Evaluations_DB.py
[0990] tldw_Server_API/app/core/DB_Management/Guardian_DB.py
[0991] tldw_Server_API/app/core/DB_Management/Ingestion_Sources_DB.py
[0992] tldw_Server_API/app/core/DB_Management/Kanban_DB.py
[0993] tldw_Server_API/app/core/DB_Management/ManuscriptDB.py
[0994] tldw_Server_API/app/core/DB_Management/Meetings_DB.py
[0995] tldw_Server_API/app/core/DB_Management/Moderation_Review_DB.py
[0996] tldw_Server_API/app/core/DB_Management/OpenWebUI_DB.py
[0997] tldw_Server_API/app/core/DB_Management/Orchestration_DB.py
[0998] tldw_Server_API/app/core/DB_Management/PersonaVisualPortability_DB.py
[0999] tldw_Server_API/app/core/DB_Management/Personalization_DB.py
[1000] tldw_Server_API/app/core/DB_Management/PromptStudioDatabase.py
[1001] tldw_Server_API/app/core/DB_Management/Prompts_DB.py
[1002] tldw_Server_API/app/core/DB_Management/ResearchSessionsDB.py
[1003] tldw_Server_API/app/core/DB_Management/Resource_Daily_Ledger.py
[1004] tldw_Server_API/app/core/DB_Management/Sandbox_Queue_DB.py
[1005] tldw_Server_API/app/core/DB_Management/Scheduled_Tasks_DB.py
[1006] tldw_Server_API/app/core/DB_Management/Sync_DB.py
[1007] tldw_Server_API/app/core/DB_Management/Tool_Catalog_DB.py
[1008] tldw_Server_API/app/core/DB_Management/TopicMonitoring_DB.py
[1009] tldw_Server_API/app/core/DB_Management/UserDatabase_v2.py
[1010] tldw_Server_API/app/core/DB_Management/Users_DB.py
[1011] tldw_Server_API/app/core/DB_Management/VNAssetPacks_DB.py
[1012] tldw_Server_API/app/core/DB_Management/VNPlay_DB.py
[1013] tldw_Server_API/app/core/DB_Management/VNPolicy_DB.py
[1014] tldw_Server_API/app/core/DB_Management/VNScripts_DB.py
[1015] tldw_Server_API/app/core/DB_Management/Voice_Registry_DB.py
[1016] tldw_Server_API/app/core/DB_Management/Watchlists_DB.py
[1017] tldw_Server_API/app/core/DB_Management/Workflows_DB.py
[1018] tldw_Server_API/app/core/DB_Management/Workflows_Scheduler_DB.py
[1019] tldw_Server_API/app/core/DB_Management/__init__.py
[1020] tldw_Server_API/app/core/DB_Management/admin_retention_preview_counts.py
[1021] tldw_Server_API/app/core/DB_Management/async_db_wrapper.py
[1043] tldw_Server_API/app/core/DB_Management/content_backend.py
[1044] tldw_Server_API/app/core/DB_Management/content_migrate.py
[1045] tldw_Server_API/app/core/DB_Management/db_errors.py
[1046] tldw_Server_API/app/core/DB_Management/db_migration.py
[1047] tldw_Server_API/app/core/DB_Management/db_path_utils.py
[1048] tldw_Server_API/app/core/DB_Management/guardian_db_resolver.py
[1049] tldw_Server_API/app/core/DB_Management/kanban_vector_search.py
[1192] tldw_Server_API/app/core/DB_Management/migrate_db.py
[1193] tldw_Server_API/app/core/DB_Management/migration_tools.py
[1194] tldw_Server_API/app/core/DB_Management/migrations.py
[1203] tldw_Server_API/app/core/DB_Management/migrations_v5_unified_evaluations.py
[1204] tldw_Server_API/app/core/DB_Management/migrations_v6_audit_logging.py
[1205] tldw_Server_API/app/core/DB_Management/migrations_v6_evaluation_recipes.py
[1206] tldw_Server_API/app/core/DB_Management/migrations_v7_synthetic_eval_workflow.py
[1207] tldw_Server_API/app/core/DB_Management/prompts_db_helpers.py
[1208] tldw_Server_API/app/core/DB_Management/scope_context.py
[1209] tldw_Server_API/app/core/DB_Management/sql_utils.py
[1210] tldw_Server_API/app/core/DB_Management/sqlite_policy.py
[1211] tldw_Server_API/app/core/DB_Management/transaction_utils.py
[1212] tldw_Server_API/app/core/DB_Management/watchlist_alert_rules_db.py
```

### core/File_Artifacts

```text
[1338] tldw_Server_API/app/core/File_Artifacts/__init__.py
[1339] tldw_Server_API/app/core/File_Artifacts/adapter_registry.py
[1340] tldw_Server_API/app/core/File_Artifacts/adapters/__init__.py
[1341] tldw_Server_API/app/core/File_Artifacts/adapters/base.py
[1342] tldw_Server_API/app/core/File_Artifacts/adapters/data_table_adapter.py
[1343] tldw_Server_API/app/core/File_Artifacts/adapters/html_table_adapter.py
[1344] tldw_Server_API/app/core/File_Artifacts/adapters/ical_adapter.py
[1345] tldw_Server_API/app/core/File_Artifacts/adapters/image_adapter.py
[1346] tldw_Server_API/app/core/File_Artifacts/adapters/markdown_table_adapter.py
[1347] tldw_Server_API/app/core/File_Artifacts/adapters/research_package_adapter.py
[1348] tldw_Server_API/app/core/File_Artifacts/adapters/table_adapter_base.py
[1349] tldw_Server_API/app/core/File_Artifacts/adapters/xlsx_adapter.py
[1350] tldw_Server_API/app/core/File_Artifacts/file_artifacts_service.py
[1351] tldw_Server_API/app/core/File_Artifacts/jobs_worker.py
[1352] tldw_Server_API/app/core/File_Artifacts/metrics.py
```

### core/Storage

```text
[2104] tldw_Server_API/app/core/Storage/__init__.py
[2105] tldw_Server_API/app/core/Storage/backup_schedule_jobs.py
[2106] tldw_Server_API/app/core/Storage/filesystem_storage.py
[2107] tldw_Server_API/app/core/Storage/generated_file_helpers.py
[2108] tldw_Server_API/app/core/Storage/quota_enforcement.py
[2109] tldw_Server_API/app/core/Storage/storage_interface.py
```

### database schema

```text
[0161] tldw_Server_API/Databases/Postgres/Schema/postgresql_users.sql
[0162] tldw_Server_API/Databases/Postgres/Schema/tool_catalogs.sql
[0163] tldw_Server_API/Databases/SQLite/Schema/sqlite_users.sql
```

### services and workers

```text
[2590] tldw_Server_API/app/services/file_artifacts_export_gc_service.py
[2739] tldw_Server_API/app/services/storage_cleanup_service.py
[2740] tldw_Server_API/app/services/storage_quota_service.py
```

### v1/API_Deps

```text
[0170] tldw_Server_API/app/api/v1/API_Deps/DB_Deps.py
[0196] tldw_Server_API/app/api/v1/API_Deps/storage_quota_guard.py
```

### v1/endpoints

```text
[0300] tldw_Server_API/app/api/v1/endpoints/files.py
[0411] tldw_Server_API/app/api/v1/endpoints/storage.py
[0412] tldw_Server_API/app/api/v1/endpoints/storage_admin_quotas.py
[0413] tldw_Server_API/app/api/v1/endpoints/storage_download.py
[0414] tldw_Server_API/app/api/v1/endpoints/storage_helpers.py
[0415] tldw_Server_API/app/api/v1/endpoints/storage_trash.py
[0416] tldw_Server_API/app/api/v1/endpoints/storage_usage.py
[0417] tldw_Server_API/app/api/v1/endpoints/storage_user_files.py
[0418] tldw_Server_API/app/api/v1/endpoints/storage_user_folders.py
```

### v1/schemas

```text
[0499] tldw_Server_API/app/api/v1/schemas/database_models.py
[0513] tldw_Server_API/app/api/v1/schemas/file_artifacts_schemas.py
[0575] tldw_Server_API/app/api/v1/schemas/storage_schemas.py
```


## Evaluations (91)

### core/Evaluations

```text
[1248] tldw_Server_API/app/core/Evaluations/__init__.py
[1249] tldw_Server_API/app/core/Evaluations/article_extraction_benchmark.py
[1250] tldw_Server_API/app/core/Evaluations/audit_adapter.py
[1251] tldw_Server_API/app/core/Evaluations/benchmark_loaders.py
[1252] tldw_Server_API/app/core/Evaluations/benchmark_registry.py
[1253] tldw_Server_API/app/core/Evaluations/benchmark_utils.py
[1254] tldw_Server_API/app/core/Evaluations/circuit_breaker.py
[1255] tldw_Server_API/app/core/Evaluations/cli/__init__.py
[1256] tldw_Server_API/app/core/Evaluations/cli/api_utils.py
[1257] tldw_Server_API/app/core/Evaluations/cli/benchmark_cli.py
[1258] tldw_Server_API/app/core/Evaluations/cli/evals_cli.py
[1259] tldw_Server_API/app/core/Evaluations/cli/evals_cli_enhanced.py
[1260] tldw_Server_API/app/core/Evaluations/cli/persona_chat_judge_cli.py
[1261] tldw_Server_API/app/core/Evaluations/config_manager.py
[1262] tldw_Server_API/app/core/Evaluations/config_validator.py
[1263] tldw_Server_API/app/core/Evaluations/configs/custom_example.yaml
[1264] tldw_Server_API/app/core/Evaluations/configs/mmlu_pro.yaml
[1265] tldw_Server_API/app/core/Evaluations/configs/simple_bench.yaml
[1266] tldw_Server_API/app/core/Evaluations/configs/simple_qa_template.yaml
[1267] tldw_Server_API/app/core/Evaluations/configs/simpleqa.yaml
[1268] tldw_Server_API/app/core/Evaluations/configs/wordbench.yaml
[1269] tldw_Server_API/app/core/Evaluations/connection_pool.py
[1270] tldw_Server_API/app/core/Evaluations/data/__init__.py
[1271] tldw_Server_API/app/core/Evaluations/data/bullshit_benchmark/__init__.py
[1272] tldw_Server_API/app/core/Evaluations/db_adapter.py
[1273] tldw_Server_API/app/core/Evaluations/embeddings_abtest_jobs.py
[1274] tldw_Server_API/app/core/Evaluations/embeddings_abtest_jobs_worker.py
[1275] tldw_Server_API/app/core/Evaluations/embeddings_abtest_metrics.py
[1276] tldw_Server_API/app/core/Evaluations/embeddings_abtest_repository.py
[1277] tldw_Server_API/app/core/Evaluations/embeddings_abtest_runner.py
[1278] tldw_Server_API/app/core/Evaluations/embeddings_abtest_service.py
[1279] tldw_Server_API/app/core/Evaluations/eval_runner.py
[1280] tldw_Server_API/app/core/Evaluations/evaluation_manager.py
[1281] tldw_Server_API/app/core/Evaluations/identity.py
[1282] tldw_Server_API/app/core/Evaluations/metrics.py
[1283] tldw_Server_API/app/core/Evaluations/metrics_advanced.py
[1284] tldw_Server_API/app/core/Evaluations/metrics_retrieval.py
[1285] tldw_Server_API/app/core/Evaluations/ms_g_eval.py
[1286] tldw_Server_API/app/core/Evaluations/ocr_evaluator.py
[1287] tldw_Server_API/app/core/Evaluations/persona_chat_judge.py
[1288] tldw_Server_API/app/core/Evaluations/persona_chat_judge_execution.py
[1289] tldw_Server_API/app/core/Evaluations/persona_chat_judge_harness.py
[1290] tldw_Server_API/app/core/Evaluations/persona_chat_judge_policy.py
[1291] tldw_Server_API/app/core/Evaluations/persona_telemetry_metrics.py
[1292] tldw_Server_API/app/core/Evaluations/qa_benchmark_helper.py
[1293] tldw_Server_API/app/core/Evaluations/rag_evaluator.py
[1294] tldw_Server_API/app/core/Evaluations/recipe_runs_jobs.py
[1295] tldw_Server_API/app/core/Evaluations/recipe_runs_jobs_worker.py
[1296] tldw_Server_API/app/core/Evaluations/recipe_runs_service.py
[1297] tldw_Server_API/app/core/Evaluations/recipes/__init__.py
[1298] tldw_Server_API/app/core/Evaluations/recipes/base.py
[1299] tldw_Server_API/app/core/Evaluations/recipes/dataset_snapshot.py
[1300] tldw_Server_API/app/core/Evaluations/recipes/embeddings_recipe_hints.py
[1301] tldw_Server_API/app/core/Evaluations/recipes/embeddings_retrieval.py
[1302] tldw_Server_API/app/core/Evaluations/recipes/persona_dialogue_tree_robustness.py
[1303] tldw_Server_API/app/core/Evaluations/recipes/rag_answer_quality.py
[1304] tldw_Server_API/app/core/Evaluations/recipes/rag_answer_quality_execution.py
[1305] tldw_Server_API/app/core/Evaluations/recipes/rag_retrieval_tuning.py
[1306] tldw_Server_API/app/core/Evaluations/recipes/rag_retrieval_tuning_candidates.py
[1307] tldw_Server_API/app/core/Evaluations/recipes/rag_retrieval_tuning_execution.py
[1308] tldw_Server_API/app/core/Evaluations/recipes/registry.py
[1309] tldw_Server_API/app/core/Evaluations/recipes/reporting.py
[1310] tldw_Server_API/app/core/Evaluations/recipes/summarization_quality.py
[1311] tldw_Server_API/app/core/Evaluations/response_quality_evaluator.py
[1312] tldw_Server_API/app/core/Evaluations/run_state.py
[1313] tldw_Server_API/app/core/Evaluations/simpleqa_eval.py
[1314] tldw_Server_API/app/core/Evaluations/synthetic_eval_generation.py
[1315] tldw_Server_API/app/core/Evaluations/synthetic_eval_repository.py
[1316] tldw_Server_API/app/core/Evaluations/synthetic_eval_service.py
[1317] tldw_Server_API/app/core/Evaluations/unified_evaluation_service.py
[1318] tldw_Server_API/app/core/Evaluations/user_rate_limiter.py
[1319] tldw_Server_API/app/core/Evaluations/webhook_identity.py
[1320] tldw_Server_API/app/core/Evaluations/webhook_manager.py
[1321] tldw_Server_API/app/core/Evaluations/webhook_security.py
[1322] tldw_Server_API/app/core/Evaluations/wordbench_runner.py
```

### services and workers

```text
[2645] tldw_Server_API/app/services/quality_eval_scheduler.py
```

### v1/endpoints

```text
[0258] tldw_Server_API/app/api/v1/endpoints/benchmark_api.py
[0287] tldw_Server_API/app/api/v1/endpoints/evaluations/__init__.py
[0288] tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_auth.py
[0289] tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_benchmarks.py
[0290] tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_crud.py
[0291] tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_datasets.py
[0292] tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_embeddings_abtest.py
[0293] tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_rag_pipeline.py
[0294] tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_recipes.py
[0295] tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_synthetic.py
[0296] tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_unified.py
[0297] tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_webhooks.py
```

### v1/schemas

```text
[0508] tldw_Server_API/app/api/v1/schemas/evaluation_recipe_schemas.py
[0509] tldw_Server_API/app/api/v1/schemas/evaluation_schema.py
[0510] tldw_Server_API/app/api/v1/schemas/evaluation_schemas_unified.py
```


## Identity, permissions, governance and billing (185)

### core/AuthNZ

```text
[0689] tldw_Server_API/app/core/AuthNZ/User_DB_Handling.py
[0690] tldw_Server_API/app/core/AuthNZ/__init__.py
[0691] tldw_Server_API/app/core/AuthNZ/admin_webhook_secrets.py
[0692] tldw_Server_API/app/core/AuthNZ/alerting.py
[0693] tldw_Server_API/app/core/AuthNZ/api_key_audit.py
[0694] tldw_Server_API/app/core/AuthNZ/api_key_crypto.py
[0695] tldw_Server_API/app/core/AuthNZ/api_key_manager.py
[0696] tldw_Server_API/app/core/AuthNZ/audit_integrity.py
[0697] tldw_Server_API/app/core/AuthNZ/auth_governor.py
[0698] tldw_Server_API/app/core/AuthNZ/auth_principal_resolver.py
[0699] tldw_Server_API/app/core/AuthNZ/byok_config.py
[0700] tldw_Server_API/app/core/AuthNZ/byok_helpers.py
[0701] tldw_Server_API/app/core/AuthNZ/byok_rotation.py
[0702] tldw_Server_API/app/core/AuthNZ/byok_runtime.py
[0703] tldw_Server_API/app/core/AuthNZ/byok_testing.py
[0704] tldw_Server_API/app/core/AuthNZ/consent_manager.py
[0705] tldw_Server_API/app/core/AuthNZ/create_admin.py
[0706] tldw_Server_API/app/core/AuthNZ/crypto_utils.py
[0707] tldw_Server_API/app/core/AuthNZ/csrf_protection.py
[0708] tldw_Server_API/app/core/AuthNZ/database.py
[0709] tldw_Server_API/app/core/AuthNZ/db_config.py
[0710] tldw_Server_API/app/core/AuthNZ/email_service.py
[0711] tldw_Server_API/app/core/AuthNZ/exceptions.py
[0712] tldw_Server_API/app/core/AuthNZ/federation/__init__.py
[0713] tldw_Server_API/app/core/AuthNZ/federation/claim_mapping.py
[0714] tldw_Server_API/app/core/AuthNZ/federation/oidc_service.py
[0715] tldw_Server_API/app/core/AuthNZ/federation/provisioning_service.py
[0716] tldw_Server_API/app/core/AuthNZ/federation/state_repo.py
[0717] tldw_Server_API/app/core/AuthNZ/initialize.py
[0718] tldw_Server_API/app/core/AuthNZ/input_validation.py
[0719] tldw_Server_API/app/core/AuthNZ/ip_allowlist.py
[0720] tldw_Server_API/app/core/AuthNZ/jwt_service.py
[0721] tldw_Server_API/app/core/AuthNZ/key_resolution.py
[0722] tldw_Server_API/app/core/AuthNZ/llm_budget_guard.py
[0723] tldw_Server_API/app/core/AuthNZ/llm_budget_middleware.py
[0724] tldw_Server_API/app/core/AuthNZ/llm_provider_overrides.py
[0725] tldw_Server_API/app/core/AuthNZ/lockout_tracker.py
[0726] tldw_Server_API/app/core/AuthNZ/mfa_service.py
[0727] tldw_Server_API/app/core/AuthNZ/migrate_to_multiuser.py
[0728] tldw_Server_API/app/core/AuthNZ/migrations.py
[0729] tldw_Server_API/app/core/AuthNZ/monitoring.py
[0730] tldw_Server_API/app/core/AuthNZ/org_rbac.py
[0731] tldw_Server_API/app/core/AuthNZ/orgs_teams.py
[0732] tldw_Server_API/app/core/AuthNZ/password_service.py
[0733] tldw_Server_API/app/core/AuthNZ/permissions.py
[0734] tldw_Server_API/app/core/AuthNZ/pg_migrations_extra.py
[0735] tldw_Server_API/app/core/AuthNZ/principal_model.py
[0736] tldw_Server_API/app/core/AuthNZ/privilege_catalog.py
[0737] tldw_Server_API/app/core/AuthNZ/quotas.py
[0738] tldw_Server_API/app/core/AuthNZ/rate_limiter.py
[0739] tldw_Server_API/app/core/AuthNZ/rbac.py
[0740] tldw_Server_API/app/core/AuthNZ/rbac_seed.py
[0741] tldw_Server_API/app/core/AuthNZ/repos/__init__.py
[0742] tldw_Server_API/app/core/AuthNZ/repos/admin_monitoring_repo.py
[0743] tldw_Server_API/app/core/AuthNZ/repos/api_keys_repo.py
[0744] tldw_Server_API/app/core/AuthNZ/repos/backup_schedules_repo.py
[0745] tldw_Server_API/app/core/AuthNZ/repos/billing_repo.py
[0746] tldw_Server_API/app/core/AuthNZ/repos/byok_oauth_state_repo.py
[0747] tldw_Server_API/app/core/AuthNZ/repos/byok_validation_runs_repo.py
[0748] tldw_Server_API/app/core/AuthNZ/repos/data_subject_requests_repo.py
[0749] tldw_Server_API/app/core/AuthNZ/repos/datetime_utils.py
[0750] tldw_Server_API/app/core/AuthNZ/repos/federated_identity_repo.py
[0751] tldw_Server_API/app/core/AuthNZ/repos/federated_managed_grant_repo.py
[0752] tldw_Server_API/app/core/AuthNZ/repos/generated_files_repo.py
[0753] tldw_Server_API/app/core/AuthNZ/repos/identity_provider_repo.py
[0754] tldw_Server_API/app/core/AuthNZ/repos/llm_provider_overrides_repo.py
[0755] tldw_Server_API/app/core/AuthNZ/repos/maintenance_rotation_runs_repo.py
[0756] tldw_Server_API/app/core/AuthNZ/repos/managed_secret_refs_repo.py
[0757] tldw_Server_API/app/core/AuthNZ/repos/mcp_hub_repo.py
[0758] tldw_Server_API/app/core/AuthNZ/repos/media_ingest_dedupe_repo.py
[0759] tldw_Server_API/app/core/AuthNZ/repos/mfa_repo.py
[0760] tldw_Server_API/app/core/AuthNZ/repos/monitoring_repo.py
[0761] tldw_Server_API/app/core/AuthNZ/repos/org_invites_repo.py
[0762] tldw_Server_API/app/core/AuthNZ/repos/org_provider_secrets_repo.py
[0763] tldw_Server_API/app/core/AuthNZ/repos/org_stt_settings_repo.py
[0764] tldw_Server_API/app/core/AuthNZ/repos/orgs_teams_repo.py
[0765] tldw_Server_API/app/core/AuthNZ/repos/prototype_workspaces_repo.py
[0766] tldw_Server_API/app/core/AuthNZ/repos/quotas_repo.py
[0767] tldw_Server_API/app/core/AuthNZ/repos/rate_limits_repo.py
[0768] tldw_Server_API/app/core/AuthNZ/repos/rbac_repo.py
[0769] tldw_Server_API/app/core/AuthNZ/repos/registration_codes_repo.py
[0770] tldw_Server_API/app/core/AuthNZ/repos/sessions_repo.py
[0771] tldw_Server_API/app/core/AuthNZ/repos/shared_workspace_repo.py
[0772] tldw_Server_API/app/core/AuthNZ/repos/storage_quotas_repo.py
[0773] tldw_Server_API/app/core/AuthNZ/repos/telegram_approvals_repo.py
[0774] tldw_Server_API/app/core/AuthNZ/repos/telegram_runtime_repo.py
[0775] tldw_Server_API/app/core/AuthNZ/repos/token_blacklist_repo.py
[0776] tldw_Server_API/app/core/AuthNZ/repos/usage_repo.py
[0777] tldw_Server_API/app/core/AuthNZ/repos/user_provider_secrets_repo.py
[0778] tldw_Server_API/app/core/AuthNZ/repos/users_repo.py
[0779] tldw_Server_API/app/core/AuthNZ/repos/workspace_provider_installations_repo.py
[0780] tldw_Server_API/app/core/AuthNZ/reset_admin_password.py
[0781] tldw_Server_API/app/core/AuthNZ/retention_policies.py
[0782] tldw_Server_API/app/core/AuthNZ/rg_startup_guard.py
[0783] tldw_Server_API/app/core/AuthNZ/run_migrations.py
[0784] tldw_Server_API/app/core/AuthNZ/scheduler.py
[0785] tldw_Server_API/app/core/AuthNZ/secret_backends/__init__.py
[0786] tldw_Server_API/app/core/AuthNZ/secret_backends/base.py
[0787] tldw_Server_API/app/core/AuthNZ/secret_backends/local_encrypted.py
[0788] tldw_Server_API/app/core/AuthNZ/secret_backends/registry.py
[0789] tldw_Server_API/app/core/AuthNZ/security_headers.py
[0790] tldw_Server_API/app/core/AuthNZ/session_manager.py
[0791] tldw_Server_API/app/core/AuthNZ/settings.py
[0792] tldw_Server_API/app/core/AuthNZ/startup_integrity.py
[0793] tldw_Server_API/app/core/AuthNZ/token_blacklist.py
[0794] tldw_Server_API/app/core/AuthNZ/usage_logging_middleware.py
[0795] tldw_Server_API/app/core/AuthNZ/user_provider_secrets.py
[0796] tldw_Server_API/app/core/AuthNZ/username_utils.py
[0797] tldw_Server_API/app/core/AuthNZ/virtual_keys.py
```

### core/Billing

```text
[0798] tldw_Server_API/app/core/Billing/__init__.py
[0799] tldw_Server_API/app/core/Billing/billing_audit.py
[0800] tldw_Server_API/app/core/Billing/enforcement.py
[0801] tldw_Server_API/app/core/Billing/overage_config.py
[0802] tldw_Server_API/app/core/Billing/plan_limits.py
[0803] tldw_Server_API/app/core/Billing/runtime_flags.py
[0804] tldw_Server_API/app/core/Billing/subscription_service.py
```

### core/Governance

```text
[1361] tldw_Server_API/app/core/Governance/__init__.py
[1362] tldw_Server_API/app/core/Governance/metrics.py
[1363] tldw_Server_API/app/core/Governance/resolver.py
[1364] tldw_Server_API/app/core/Governance/service.py
[1365] tldw_Server_API/app/core/Governance/store.py
[1366] tldw_Server_API/app/core/Governance/types.py
```

### core/PrivilegeMaps

```text
[1782] tldw_Server_API/app/core/PrivilegeMaps/__init__.py
[1783] tldw_Server_API/app/core/PrivilegeMaps/cache.py
[1784] tldw_Server_API/app/core/PrivilegeMaps/introspection.py
[1785] tldw_Server_API/app/core/PrivilegeMaps/service.py
[1786] tldw_Server_API/app/core/PrivilegeMaps/snapshots.py
[1787] tldw_Server_API/app/core/PrivilegeMaps/startup.py
[1788] tldw_Server_API/app/core/PrivilegeMaps/trends.py
```

### core/Sharing

```text
[2075] tldw_Server_API/app/core/Sharing/__init__.py
[2076] tldw_Server_API/app/core/Sharing/clone_service.py
[2077] tldw_Server_API/app/core/Sharing/share_audit_service.py
[2078] tldw_Server_API/app/core/Sharing/share_audit_unified_migration.py
[2079] tldw_Server_API/app/core/Sharing/share_token_service.py
[2080] tldw_Server_API/app/core/Sharing/shared_workspace_resolver.py
[2081] tldw_Server_API/app/core/Sharing/unified_share_audit.py
[2082] tldw_Server_API/app/core/Sharing/workspace_deletion_hook.py
```

### core/UserProfiles

```text
[2253] tldw_Server_API/app/core/UserProfiles/__init__.py
[2254] tldw_Server_API/app/core/UserProfiles/bulk_command_service.py
[2255] tldw_Server_API/app/core/UserProfiles/command_service.py
[2256] tldw_Server_API/app/core/UserProfiles/contracts.py
[2257] tldw_Server_API/app/core/UserProfiles/effects.py
[2258] tldw_Server_API/app/core/UserProfiles/error_mapping.py
[2259] tldw_Server_API/app/core/UserProfiles/overrides_repo.py
[2260] tldw_Server_API/app/core/UserProfiles/planner.py
[2261] tldw_Server_API/app/core/UserProfiles/query_service.py
[2262] tldw_Server_API/app/core/UserProfiles/response_mappers.py
[2263] tldw_Server_API/app/core/UserProfiles/service.py
[2264] tldw_Server_API/app/core/UserProfiles/update_service.py
[2265] tldw_Server_API/app/core/UserProfiles/user_profile_catalog.py
```

### services and workers

```text
[2577] tldw_Server_API/app/services/auth_service.py
[2578] tldw_Server_API/app/services/budget_audit_service.py
[2638] tldw_Server_API/app/services/org_invite_service.py
[2644] tldw_Server_API/app/services/privilege_snapshot_worker.py
[2745] tldw_Server_API/app/services/trial_management_service.py
```

### v1/API_Deps

```text
[0177] tldw_Server_API/app/api/v1/API_Deps/auth_deps.py
[0179] tldw_Server_API/app/api/v1/API_Deps/billing_deps.py
[0182] tldw_Server_API/app/api/v1/API_Deps/federation_deps.py
[0184] tldw_Server_API/app/api/v1/API_Deps/guardian_deps.py
[0192] tldw_Server_API/app/api/v1/API_Deps/org_deps.py
```

### v1/endpoints

```text
[0256] tldw_Server_API/app/api/v1/endpoints/auth.py
[0257] tldw_Server_API/app/api/v1/endpoints/authnz_debug.py
[0259] tldw_Server_API/app/api/v1/endpoints/billing.py
[0280] tldw_Server_API/app/api/v1/endpoints/consent.py
[0298] tldw_Server_API/app/api/v1/endpoints/family_wizard.py
[0302] tldw_Server_API/app/api/v1/endpoints/guardian_controls.py
[0368] tldw_Server_API/app/api/v1/endpoints/org_invites.py
[0369] tldw_Server_API/app/api/v1/endpoints/orgs.py
[0375] tldw_Server_API/app/api/v1/endpoints/privileges.py
[0404] tldw_Server_API/app/api/v1/endpoints/shared_keys_scoped.py
[0405] tldw_Server_API/app/api/v1/endpoints/sharing.py
[0428] tldw_Server_API/app/api/v1/endpoints/user_keys.py
[0429] tldw_Server_API/app/api/v1/endpoints/users.py
```

### v1/schemas

```text
[0472] tldw_Server_API/app/api/v1/schemas/auth.py
[0473] tldw_Server_API/app/api/v1/schemas/auth_schemas.py
[0474] tldw_Server_API/app/api/v1/schemas/billing_schemas.py
[0497] tldw_Server_API/app/api/v1/schemas/consent_schemas.py
[0511] tldw_Server_API/app/api/v1/schemas/family_wizard_schemas.py
[0515] tldw_Server_API/app/api/v1/schemas/guardian_schemas.py
[0540] tldw_Server_API/app/api/v1/schemas/org_team_schemas.py
[0547] tldw_Server_API/app/api/v1/schemas/privileges.py
[0572] tldw_Server_API/app/api/v1/schemas/sharing_schemas.py
[0586] tldw_Server_API/app/api/v1/schemas/user_keys.py
[0587] tldw_Server_API/app/api/v1/schemas/user_profile_schemas.py
```

### v2/endpoints

```text
[0618] tldw_Server_API/app/api/v2/endpoints/user_profiles.py
```


## Integrations, notifications and watchlists (58)

### core/Integrations

```text
[1480] tldw_Server_API/app/core/Integrations/__init__.py
[1481] tldw_Server_API/app/core/Integrations/weather_providers.py
```

### core/Meetings

```text
[1675] tldw_Server_API/app/core/Meetings/__init__.py
[1676] tldw_Server_API/app/core/Meetings/artifact_service.py
[1677] tldw_Server_API/app/core/Meetings/events_service.py
[1678] tldw_Server_API/app/core/Meetings/integration_service.py
[1679] tldw_Server_API/app/core/Meetings/session_service.py
[1680] tldw_Server_API/app/core/Meetings/stream_adapter.py
[1681] tldw_Server_API/app/core/Meetings/template_service.py
```

### core/Notifications

```text
[1720] tldw_Server_API/app/core/Notifications/__init__.py
[1721] tldw_Server_API/app/core/Notifications/email_delivery.py
[1722] tldw_Server_API/app/core/Notifications/service.py
```

### core/Telegram

```text
[2216] tldw_Server_API/app/core/Telegram/session_mapper.py
```

### core/Watchlists

```text
[2340] tldw_Server_API/app/core/Watchlists/__init__.py
[2341] tldw_Server_API/app/core/Watchlists/alert_rules.py
[2342] tldw_Server_API/app/core/Watchlists/audio_artifact_projection.py
[2343] tldw_Server_API/app/core/Watchlists/audio_briefing_workflow.py
[2344] tldw_Server_API/app/core/Watchlists/content_alerts.py
[2345] tldw_Server_API/app/core/Watchlists/fetchers.py
[2346] tldw_Server_API/app/core/Watchlists/filters.py
[2347] tldw_Server_API/app/core/Watchlists/opml.py
[2348] tldw_Server_API/app/core/Watchlists/output_enrichment_handler.py
[2349] tldw_Server_API/app/core/Watchlists/pipeline.py
[2350] tldw_Server_API/app/core/Watchlists/report_evidence.py
[2351] tldw_Server_API/app/core/Watchlists/template_composer_ast.py
[2352] tldw_Server_API/app/core/Watchlists/template_composer_roundtrip.py
[2353] tldw_Server_API/app/core/Watchlists/template_store.py
[2354] tldw_Server_API/app/core/Watchlists/watchlists_telemetry_metrics.py
[2355] tldw_Server_API/app/core/Watchlists/websub.py
```

### services and workers

```text
[2583] tldw_Server_API/app/services/connectors_sync_scheduler.py
[2584] tldw_Server_API/app/services/connectors_worker.py
[2594] tldw_Server_API/app/services/integrations_control_plane_service.py
[2636] tldw_Server_API/app/services/meetings_webhook_dlq_service.py
[2637] tldw_Server_API/app/services/notifications_prune_service.py
[2743] tldw_Server_API/app/services/telegram_delivery_service.py
[2744] tldw_Server_API/app/services/telegram_execution_identity_service.py
```

### v1/API_Deps

```text
[0171] tldw_Server_API/app/api/v1/API_Deps/Meetings_DB_Deps.py
[0174] tldw_Server_API/app/api/v1/API_Deps/Watchlists_DB_Deps.py
```

### v1/endpoints

```text
[0279] tldw_Server_API/app/api/v1/endpoints/connectors.py
[0282] tldw_Server_API/app/api/v1/endpoints/discord.py
[0283] tldw_Server_API/app/api/v1/endpoints/discord_oauth_admin.py
[0284] tldw_Server_API/app/api/v1/endpoints/discord_support.py
[0285] tldw_Server_API/app/api/v1/endpoints/email.py
[0305] tldw_Server_API/app/api/v1/endpoints/integrations_control_plane.py
[0357] tldw_Server_API/app/api/v1/endpoints/meetings.py
[0366] tldw_Server_API/app/api/v1/endpoints/notifications.py
[0407] tldw_Server_API/app/api/v1/endpoints/slack.py
[0408] tldw_Server_API/app/api/v1/endpoints/slack_oauth_admin.py
[0409] tldw_Server_API/app/api/v1/endpoints/slack_support.py
[0421] tldw_Server_API/app/api/v1/endpoints/telegram.py
[0422] tldw_Server_API/app/api/v1/endpoints/telegram_support.py
[0438] tldw_Server_API/app/api/v1/endpoints/watchlist_alert_rules.py
[0439] tldw_Server_API/app/api/v1/endpoints/watchlists.py
```

### v1/schemas

```text
[0496] tldw_Server_API/app/api/v1/schemas/connectors.py
[0518] tldw_Server_API/app/api/v1/schemas/integrations_control_plane_schemas.py
[0529] tldw_Server_API/app/api/v1/schemas/meetings_schemas.py
[0581] tldw_Server_API/app/api/v1/schemas/telegram_schemas.py
[0595] tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py
```


## Jobs, schedules and workflows (183)

### core/Jobs

```text
[1482] tldw_Server_API/app/core/Jobs/__init__.py
[1483] tldw_Server_API/app/core/Jobs/audit_bridge.py
[1484] tldw_Server_API/app/core/Jobs/event_stream.py
[1485] tldw_Server_API/app/core/Jobs/fair_share.py
[1486] tldw_Server_API/app/core/Jobs/manager.py
[1487] tldw_Server_API/app/core/Jobs/metrics.py
[1488] tldw_Server_API/app/core/Jobs/migrations.py
[1489] tldw_Server_API/app/core/Jobs/models.py
[1490] tldw_Server_API/app/core/Jobs/pg_migrations.py
[1491] tldw_Server_API/app/core/Jobs/pg_util.py
[1492] tldw_Server_API/app/core/Jobs/tracing.py
[1493] tldw_Server_API/app/core/Jobs/worker_sdk.py
[1494] tldw_Server_API/app/core/Jobs/worker_utils.py
```

### core/Scheduler

```text
[2014] tldw_Server_API/app/core/Scheduler/__init__.py
[2015] tldw_Server_API/app/core/Scheduler/authorization.py
[2016] tldw_Server_API/app/core/Scheduler/backends/__init__.py
[2017] tldw_Server_API/app/core/Scheduler/backends/factory.py
[2018] tldw_Server_API/app/core/Scheduler/backends/memory_backend.py
[2019] tldw_Server_API/app/core/Scheduler/backends/postgresql_backend.py
[2020] tldw_Server_API/app/core/Scheduler/backends/sqlite_backend.py
[2021] tldw_Server_API/app/core/Scheduler/base/__init__.py
[2022] tldw_Server_API/app/core/Scheduler/base/exceptions.py
[2023] tldw_Server_API/app/core/Scheduler/base/queue_backend.py
[2024] tldw_Server_API/app/core/Scheduler/base/registry.py
[2025] tldw_Server_API/app/core/Scheduler/base/task.py
[2026] tldw_Server_API/app/core/Scheduler/config.py
[2027] tldw_Server_API/app/core/Scheduler/core/AuthNZ/__init__.py
[2028] tldw_Server_API/app/core/Scheduler/core/AuthNZ/scheduler.py
[2029] tldw_Server_API/app/core/Scheduler/core/__init__.py
[2030] tldw_Server_API/app/core/Scheduler/core/async_write_buffer.py
[2031] tldw_Server_API/app/core/Scheduler/core/improved_worker_pool.py
[2032] tldw_Server_API/app/core/Scheduler/core/leader_election.py
[2033] tldw_Server_API/app/core/Scheduler/core/worker_pool.py
[2034] tldw_Server_API/app/core/Scheduler/core/write_buffer.py
[2035] tldw_Server_API/app/core/Scheduler/handlers/acp.py
[2036] tldw_Server_API/app/core/Scheduler/handlers/watchlists.py
[2037] tldw_Server_API/app/core/Scheduler/handlers/workflows.py
[2038] tldw_Server_API/app/core/Scheduler/migrations/migrate.py
[2039] tldw_Server_API/app/core/Scheduler/monitoring/__init__.py
[2040] tldw_Server_API/app/core/Scheduler/queues/__init__.py
[2041] tldw_Server_API/app/core/Scheduler/scheduler.py
[2042] tldw_Server_API/app/core/Scheduler/services/__init__.py
[2043] tldw_Server_API/app/core/Scheduler/services/dependency_service.py
[2044] tldw_Server_API/app/core/Scheduler/services/lease_service.py
[2045] tldw_Server_API/app/core/Scheduler/services/payload_service.py
```

### core/Sync

```text
[2129] tldw_Server_API/app/core/Sync/Sync_Client.py
[2130] tldw_Server_API/app/core/Sync/__init__.py
[2131] tldw_Server_API/app/core/Sync/sync_contract.py
[2132] tldw_Server_API/app/core/Sync/v2/__init__.py
[2133] tldw_Server_API/app/core/Sync/v2/adapters.py
[2134] tldw_Server_API/app/core/Sync/v2/blob_store.py
[2135] tldw_Server_API/app/core/Sync/v2/domain_adapters/__init__.py
[2136] tldw_Server_API/app/core/Sync/v2/domain_adapters/_lineage.py
[2137] tldw_Server_API/app/core/Sync/v2/domain_adapters/chat.py
[2138] tldw_Server_API/app/core/Sync/v2/domain_adapters/media.py
[2139] tldw_Server_API/app/core/Sync/v2/domain_adapters/notes.py
[2140] tldw_Server_API/app/core/Sync/v2/domain_adapters/source_cache.py
[2141] tldw_Server_API/app/core/Sync/v2/domain_adapters/workspaces.py
[2142] tldw_Server_API/app/core/Sync/v2/errors.py
[2143] tldw_Server_API/app/core/Sync/v2/factory.py
[2144] tldw_Server_API/app/core/Sync/v2/materializers/__init__.py
[2145] tldw_Server_API/app/core/Sync/v2/materializers/attachment_refs.py
[2146] tldw_Server_API/app/core/Sync/v2/materializers/base.py
[2147] tldw_Server_API/app/core/Sync/v2/materializers/chat.py
[2148] tldw_Server_API/app/core/Sync/v2/materializers/media_metadata.py
[2149] tldw_Server_API/app/core/Sync/v2/materializers/notes.py
[2150] tldw_Server_API/app/core/Sync/v2/materializers/source_cache.py
[2151] tldw_Server_API/app/core/Sync/v2/models.py
[2152] tldw_Server_API/app/core/Sync/v2/profile.py
[2153] tldw_Server_API/app/core/Sync/v2/replay.py
[2154] tldw_Server_API/app/core/Sync/v2/restore.py
[2155] tldw_Server_API/app/core/Sync/v2/security.py
[2156] tldw_Server_API/app/core/Sync/v2/server_origin.py
[2157] tldw_Server_API/app/core/Sync/v2/service.py
[2158] tldw_Server_API/app/core/Sync/v2/store.py
```

### core/Workflows

```text
[2393] tldw_Server_API/app/core/Workflows/__init__.py
[2394] tldw_Server_API/app/core/Workflows/adapters/__init__.py
[2395] tldw_Server_API/app/core/Workflows/adapters/_base.py
[2396] tldw_Server_API/app/core/Workflows/adapters/_common.py
[2397] tldw_Server_API/app/core/Workflows/adapters/_registry.py
[2398] tldw_Server_API/app/core/Workflows/adapters/audio/__init__.py
[2399] tldw_Server_API/app/core/Workflows/adapters/audio/_config.py
[2400] tldw_Server_API/app/core/Workflows/adapters/audio/diarize.py
[2401] tldw_Server_API/app/core/Workflows/adapters/audio/multi_voice_tts.py
[2402] tldw_Server_API/app/core/Workflows/adapters/audio/processing.py
[2403] tldw_Server_API/app/core/Workflows/adapters/audio/stt.py
[2404] tldw_Server_API/app/core/Workflows/adapters/audio/tts.py
[2405] tldw_Server_API/app/core/Workflows/adapters/content/__init__.py
[2406] tldw_Server_API/app/core/Workflows/adapters/content/_config.py
[2407] tldw_Server_API/app/core/Workflows/adapters/content/audio_briefing.py
[2408] tldw_Server_API/app/core/Workflows/adapters/content/citations.py
[2409] tldw_Server_API/app/core/Workflows/adapters/content/generation.py
[2410] tldw_Server_API/app/core/Workflows/adapters/content/image.py
[2411] tldw_Server_API/app/core/Workflows/adapters/content/rerank.py
[2412] tldw_Server_API/app/core/Workflows/adapters/content/summarize.py
[2413] tldw_Server_API/app/core/Workflows/adapters/control/__init__.py
[2414] tldw_Server_API/app/core/Workflows/adapters/control/_config.py
[2415] tldw_Server_API/app/core/Workflows/adapters/control/flow.py
[2416] tldw_Server_API/app/core/Workflows/adapters/control/orchestration.py
[2417] tldw_Server_API/app/core/Workflows/adapters/control/state.py
[2418] tldw_Server_API/app/core/Workflows/adapters/evaluation/__init__.py
[2419] tldw_Server_API/app/core/Workflows/adapters/evaluation/_config.py
[2420] tldw_Server_API/app/core/Workflows/adapters/evaluation/eval.py
[2421] tldw_Server_API/app/core/Workflows/adapters/integration/__init__.py
[2422] tldw_Server_API/app/core/Workflows/adapters/integration/_config.py
[2423] tldw_Server_API/app/core/Workflows/adapters/integration/acp.py
[2424] tldw_Server_API/app/core/Workflows/adapters/integration/email.py
[2425] tldw_Server_API/app/core/Workflows/adapters/integration/github.py
[2426] tldw_Server_API/app/core/Workflows/adapters/integration/mcp.py
[2427] tldw_Server_API/app/core/Workflows/adapters/integration/messaging.py
[2428] tldw_Server_API/app/core/Workflows/adapters/integration/podcast_rss.py
[2429] tldw_Server_API/app/core/Workflows/adapters/integration/storage.py
[2430] tldw_Server_API/app/core/Workflows/adapters/integration/webhook.py
[2431] tldw_Server_API/app/core/Workflows/adapters/knowledge/__init__.py
[2432] tldw_Server_API/app/core/Workflows/adapters/knowledge/_config.py
[2433] tldw_Server_API/app/core/Workflows/adapters/knowledge/crud.py
[2434] tldw_Server_API/app/core/Workflows/adapters/llm/__init__.py
[2435] tldw_Server_API/app/core/Workflows/adapters/llm/_config.py
[2436] tldw_Server_API/app/core/Workflows/adapters/llm/llm.py
[2437] tldw_Server_API/app/core/Workflows/adapters/llm/moderation.py
[2438] tldw_Server_API/app/core/Workflows/adapters/llm/translate.py
[2439] tldw_Server_API/app/core/Workflows/adapters/media/__init__.py
[2440] tldw_Server_API/app/core/Workflows/adapters/media/_config.py
[2441] tldw_Server_API/app/core/Workflows/adapters/media/documents.py
[2442] tldw_Server_API/app/core/Workflows/adapters/media/ingest.py
[2443] tldw_Server_API/app/core/Workflows/adapters/rag/__init__.py
[2444] tldw_Server_API/app/core/Workflows/adapters/rag/_config.py
[2445] tldw_Server_API/app/core/Workflows/adapters/rag/query.py
[2446] tldw_Server_API/app/core/Workflows/adapters/rag/search.py
[2447] tldw_Server_API/app/core/Workflows/adapters/research/__init__.py
[2448] tldw_Server_API/app/core/Workflows/adapters/research/_config.py
[2449] tldw_Server_API/app/core/Workflows/adapters/research/bibliography.py
[2450] tldw_Server_API/app/core/Workflows/adapters/research/launch.py
[2451] tldw_Server_API/app/core/Workflows/adapters/research/load_bundle.py
[2452] tldw_Server_API/app/core/Workflows/adapters/research/search.py
[2453] tldw_Server_API/app/core/Workflows/adapters/research/select_bundle_fields.py
[2454] tldw_Server_API/app/core/Workflows/adapters/research/wait.py
[2455] tldw_Server_API/app/core/Workflows/adapters/text/__init__.py
[2456] tldw_Server_API/app/core/Workflows/adapters/text/_config.py
[2457] tldw_Server_API/app/core/Workflows/adapters/text/conversion.py
[2458] tldw_Server_API/app/core/Workflows/adapters/text/nlp.py
[2459] tldw_Server_API/app/core/Workflows/adapters/text/transform.py
[2460] tldw_Server_API/app/core/Workflows/adapters/utility/__init__.py
[2461] tldw_Server_API/app/core/Workflows/adapters/utility/_config.py
[2462] tldw_Server_API/app/core/Workflows/adapters/utility/misc.py
[2463] tldw_Server_API/app/core/Workflows/adapters/video/__init__.py
[2464] tldw_Server_API/app/core/Workflows/adapters/video/_config.py
[2465] tldw_Server_API/app/core/Workflows/adapters/video/processing.py
[2466] tldw_Server_API/app/core/Workflows/adapters/video/subtitles.py
[2467] tldw_Server_API/app/core/Workflows/capabilities.py
[2468] tldw_Server_API/app/core/Workflows/daily_ledger.py
[2469] tldw_Server_API/app/core/Workflows/engine.py
[2470] tldw_Server_API/app/core/Workflows/failures.py
[2471] tldw_Server_API/app/core/Workflows/investigation.py
[2472] tldw_Server_API/app/core/Workflows/metrics.py
[2473] tldw_Server_API/app/core/Workflows/registry.py
[2474] tldw_Server_API/app/core/Workflows/research_wait_bridge.py
[2475] tldw_Server_API/app/core/Workflows/subprocess_utils.py
```

### services and workers

```text
[2585] tldw_Server_API/app/services/core_jobs_worker.py
[2595] tldw_Server_API/app/services/jobs_crypto_rotate_service.py
[2596] tldw_Server_API/app/services/jobs_integrity_service.py
[2597] tldw_Server_API/app/services/jobs_metrics_service.py
[2598] tldw_Server_API/app/services/jobs_notifications_service.py
[2599] tldw_Server_API/app/services/jobs_prune_scheduler.py
[2600] tldw_Server_API/app/services/jobs_webhooks_service.py
[2652] tldw_Server_API/app/services/scheduled_task_automation_service.py
[2653] tldw_Server_API/app/services/scheduled_tasks_control_plane_service.py
[2752] tldw_Server_API/app/services/workflows_artifact_gc_service.py
[2753] tldw_Server_API/app/services/workflows_db_maintenance.py
[2754] tldw_Server_API/app/services/workflows_scheduler.py
[2755] tldw_Server_API/app/services/workflows_webhook_dlq_service.py
```

### v1/API_Deps

```text
[0175] tldw_Server_API/app/api/v1/API_Deps/Workflows_DB_Deps.py
[0185] tldw_Server_API/app/api/v1/API_Deps/jobs_deps.py
```

### v1/endpoints

```text
[0307] tldw_Server_API/app/api/v1/endpoints/jobs_admin.py
[0400] tldw_Server_API/app/api/v1/endpoints/scheduled_tasks_control_plane.py
[0401] tldw_Server_API/app/api/v1/endpoints/scheduler_workflows.py
[0420] tldw_Server_API/app/api/v1/endpoints/sync.py
[0442] tldw_Server_API/app/api/v1/endpoints/workflows.py
```

### v1/schemas

```text
[0569] tldw_Server_API/app/api/v1/schemas/scheduled_tasks_automation_schemas.py
[0570] tldw_Server_API/app/api/v1/schemas/scheduled_tasks_control_plane_schemas.py
[0578] tldw_Server_API/app/api/v1/schemas/sync_server_models.py
[0579] tldw_Server_API/app/api/v1/schemas/sync_v2_models.py
[0599] tldw_Server_API/app/api/v1/schemas/workflows.py
```


## Knowledge, learning and workspaces (165)

### core/Collections

```text
[0971] tldw_Server_API/app/core/Collections/__init__.py
[0972] tldw_Server_API/app/core/Collections/embedding_queue.py
[0973] tldw_Server_API/app/core/Collections/reading_digest_jobs.py
[0974] tldw_Server_API/app/core/Collections/reading_digest_jobs_worker.py
[0975] tldw_Server_API/app/core/Collections/reading_import_jobs.py
[0976] tldw_Server_API/app/core/Collections/reading_import_jobs_worker.py
[0977] tldw_Server_API/app/core/Collections/reading_importers.py
[0978] tldw_Server_API/app/core/Collections/reading_service.py
[0979] tldw_Server_API/app/core/Collections/utils.py
```

### core/Data_Tables

```text
[1213] tldw_Server_API/app/core/Data_Tables/__init__.py
[1214] tldw_Server_API/app/core/Data_Tables/jobs_worker.py
```

### core/Flashcards

```text
[1353] tldw_Server_API/app/core/Flashcards/__init__.py
[1354] tldw_Server_API/app/core/Flashcards/apkg_exporter.py
[1355] tldw_Server_API/app/core/Flashcards/apkg_importer.py
[1356] tldw_Server_API/app/core/Flashcards/asset_refs.py
[1357] tldw_Server_API/app/core/Flashcards/scheduler_fsrs.py
[1358] tldw_Server_API/app/core/Flashcards/scheduler_sm2.py
[1359] tldw_Server_API/app/core/Flashcards/structured_qa_import.py
[1360] tldw_Server_API/app/core/Flashcards/study_assistant.py
```

### core/Notes

```text
[1706] tldw_Server_API/app/core/Notes/Notes_Library.py
[1707] tldw_Server_API/app/core/Notes/__init__.py
[1708] tldw_Server_API/app/core/Notes/studio_markdown.py
[1709] tldw_Server_API/app/core/Notes/studio_service.py
```

### core/Notes_Graph

```text
[1710] tldw_Server_API/app/core/Notes_Graph/__init__.py
[1711] tldw_Server_API/app/core/Notes_Graph/formatters.py
[1712] tldw_Server_API/app/core/Notes_Graph/graph_cache.py
[1713] tldw_Server_API/app/core/Notes_Graph/graph_service.py
[1714] tldw_Server_API/app/core/Notes_Graph/wikilink_parser.py
```

### core/Notes_Tasks

```text
[1715] tldw_Server_API/app/core/Notes_Tasks/__init__.py
[1716] tldw_Server_API/app/core/Notes_Tasks/markdown_parser.py
[1717] tldw_Server_API/app/core/Notes_Tasks/models.py
[1718] tldw_Server_API/app/core/Notes_Tasks/reconciler.py
[1719] tldw_Server_API/app/core/Notes_Tasks/service.py
```

### core/Reminders

```text
[1925] tldw_Server_API/app/core/Reminders/__init__.py
[1926] tldw_Server_API/app/core/Reminders/reminder_jobs.py
[1927] tldw_Server_API/app/core/Reminders/reminders_service.py
```

### core/Slides

```text
[2090] tldw_Server_API/app/core/Slides/__init__.py
[2091] tldw_Server_API/app/core/Slides/presentation_rendering.py
[2092] tldw_Server_API/app/core/Slides/slides_assets.py
[2093] tldw_Server_API/app/core/Slides/slides_db.py
[2094] tldw_Server_API/app/core/Slides/slides_export.py
[2095] tldw_Server_API/app/core/Slides/slides_generator.py
[2096] tldw_Server_API/app/core/Slides/slides_images.py
[2097] tldw_Server_API/app/core/Slides/slides_templates.py
[2098] tldw_Server_API/app/core/Slides/visual_style_catalog.py
[2099] tldw_Server_API/app/core/Slides/visual_style_generation.py
[2100] tldw_Server_API/app/core/Slides/visual_style_packs.py
[2101] tldw_Server_API/app/core/Slides/visual_style_profiles.py
[2102] tldw_Server_API/app/core/Slides/visual_style_resolver.py
[2103] tldw_Server_API/app/core/Slides/visual_styles.py
```

### core/StudyPacks

```text
[2114] tldw_Server_API/app/core/StudyPacks/__init__.py
[2115] tldw_Server_API/app/core/StudyPacks/generation_service.py
[2116] tldw_Server_API/app/core/StudyPacks/jobs.py
[2117] tldw_Server_API/app/core/StudyPacks/provenance.py
[2118] tldw_Server_API/app/core/StudyPacks/source_resolver.py
[2119] tldw_Server_API/app/core/StudyPacks/types.py
```

### core/StudySuggestions

```text
[2120] tldw_Server_API/app/core/StudySuggestions/__init__.py
[2121] tldw_Server_API/app/core/StudySuggestions/actions.py
[2122] tldw_Server_API/app/core/StudySuggestions/flashcard_adapter.py
[2123] tldw_Server_API/app/core/StudySuggestions/jobs.py
[2124] tldw_Server_API/app/core/StudySuggestions/quiz_adapter.py
[2125] tldw_Server_API/app/core/StudySuggestions/snapshot_service.py
[2126] tldw_Server_API/app/core/StudySuggestions/topic_aliases.py
[2127] tldw_Server_API/app/core/StudySuggestions/topic_pipeline.py
[2128] tldw_Server_API/app/core/StudySuggestions/types.py
```

### core/Workspaces

```text
[2476] tldw_Server_API/app/core/Workspaces/__init__.py
[2477] tldw_Server_API/app/core/Workspaces/activity_index.py
[2478] tldw_Server_API/app/core/Workspaces/context.py
[2479] tldw_Server_API/app/core/Workspaces/eligibility.py
[2480] tldw_Server_API/app/core/Workspaces/file_inventory_ignore.py
[2481] tldw_Server_API/app/core/Workspaces/file_inventory_jobs.py
[2482] tldw_Server_API/app/core/Workspaces/file_inventory_models.py
[2483] tldw_Server_API/app/core/Workspaces/file_inventory_scanner.py
[2484] tldw_Server_API/app/core/Workspaces/membership_adapters.py
[2485] tldw_Server_API/app/core/Workspaces/membership_models.py
[2486] tldw_Server_API/app/core/Workspaces/membership_request_metadata.py
[2487] tldw_Server_API/app/core/Workspaces/membership_service.py
[2488] tldw_Server_API/app/core/Workspaces/models.py
[2489] tldw_Server_API/app/core/Workspaces/operations.py
[2490] tldw_Server_API/app/core/Workspaces/root_binding_service.py
[2491] tldw_Server_API/app/core/Workspaces/runtime_bindings.py
[2492] tldw_Server_API/app/core/Workspaces/sandbox_root_provisioning.py
[2493] tldw_Server_API/app/core/Workspaces/service_capabilities.py
[2494] tldw_Server_API/app/core/Workspaces/source_jobs.py
[2495] tldw_Server_API/app/core/Workspaces/status_projection.py
[2496] tldw_Server_API/app/core/Workspaces/workspace_artifact_exports.py
```

### core/Writing

```text
[2497] tldw_Server_API/app/core/Writing/__init__.py
[2498] tldw_Server_API/app/core/Writing/manuscript_analysis.py
[2499] tldw_Server_API/app/core/Writing/note_title.py
```

### services and workers

```text
[2601] tldw_Server_API/app/services/kanban_activity_cleanup_service.py
[2602] tldw_Server_API/app/services/kanban_purge_service.py
[2639] tldw_Server_API/app/services/outputs_purge_scheduler.py
[2640] tldw_Server_API/app/services/outputs_service.py
[2643] tldw_Server_API/app/services/presentation_render_jobs_worker.py
[2646] tldw_Server_API/app/services/quiz_generator.py
[2647] tldw_Server_API/app/services/quiz_source_resolver.py
[2648] tldw_Server_API/app/services/reading_digest_scheduler.py
[2650] tldw_Server_API/app/services/reminder_jobs_worker.py
[2651] tldw_Server_API/app/services/reminders_scheduler.py
[2741] tldw_Server_API/app/services/study_pack_jobs_worker.py
[2742] tldw_Server_API/app/services/study_suggestions_jobs_worker.py
[2756] tldw_Server_API/app/services/workspace_discovery_service.py
[2757] tldw_Server_API/app/services/workspace_file_inventory_jobs_worker.py
[2758] tldw_Server_API/app/services/workspace_health_service.py
```

### v1/API_Deps

```text
[0169] tldw_Server_API/app/api/v1/API_Deps/Collections_DB_Deps.py
[0173] tldw_Server_API/app/api/v1/API_Deps/Slides_DB_Deps.py
[0186] tldw_Server_API/app/api/v1/API_Deps/kanban_deps.py
```

### v1/endpoints

```text
[0274] tldw_Server_API/app/api/v1/endpoints/collections_feeds.py
[0275] tldw_Server_API/app/api/v1/endpoints/collections_websub.py
[0281] tldw_Server_API/app/api/v1/endpoints/data_tables.py
[0301] tldw_Server_API/app/api/v1/endpoints/flashcards.py
[0306] tldw_Server_API/app/api/v1/endpoints/items.py
[0308] tldw_Server_API/app/api/v1/endpoints/kanban/__init__.py
[0309] tldw_Server_API/app/api/v1/endpoints/kanban/_kanban_utils.py
[0310] tldw_Server_API/app/api/v1/endpoints/kanban/kanban_boards.py
[0311] tldw_Server_API/app/api/v1/endpoints/kanban/kanban_cards.py
[0312] tldw_Server_API/app/api/v1/endpoints/kanban/kanban_checklists.py
[0313] tldw_Server_API/app/api/v1/endpoints/kanban/kanban_comments.py
[0314] tldw_Server_API/app/api/v1/endpoints/kanban/kanban_labels.py
[0315] tldw_Server_API/app/api/v1/endpoints/kanban/kanban_links.py
[0316] tldw_Server_API/app/api/v1/endpoints/kanban/kanban_lists.py
[0317] tldw_Server_API/app/api/v1/endpoints/kanban/kanban_search.py
[0318] tldw_Server_API/app/api/v1/endpoints/kanban/kanban_workflow.py
[0363] tldw_Server_API/app/api/v1/endpoints/notes.py
[0364] tldw_Server_API/app/api/v1/endpoints/notes_graph.py
[0365] tldw_Server_API/app/api/v1/endpoints/notes_tasks.py
[0370] tldw_Server_API/app/api/v1/endpoints/outputs.py
[0371] tldw_Server_API/app/api/v1/endpoints/outputs_templates.py
[0386] tldw_Server_API/app/api/v1/endpoints/quizzes.py
[0389] tldw_Server_API/app/api/v1/endpoints/reading.py
[0390] tldw_Server_API/app/api/v1/endpoints/reading_highlights.py
[0391] tldw_Server_API/app/api/v1/endpoints/reminders.py
[0410] tldw_Server_API/app/api/v1/endpoints/slides.py
[0419] tldw_Server_API/app/api/v1/endpoints/study_suggestions.py
[0443] tldw_Server_API/app/api/v1/endpoints/workspace_eligibility.py
[0444] tldw_Server_API/app/api/v1/endpoints/workspace_memberships.py
[0445] tldw_Server_API/app/api/v1/endpoints/workspace_migrations.py
[0446] tldw_Server_API/app/api/v1/endpoints/workspaces.py
[0447] tldw_Server_API/app/api/v1/endpoints/workspaces_rate_limit_policy.py
[0448] tldw_Server_API/app/api/v1/endpoints/writing.py
[0449] tldw_Server_API/app/api/v1/endpoints/writing_manuscripts.py
```

### v1/schemas

```text
[0492] tldw_Server_API/app/api/v1/schemas/collections_feeds_schemas.py
[0493] tldw_Server_API/app/api/v1/schemas/collections_websub_schemas.py
[0498] tldw_Server_API/app/api/v1/schemas/data_tables_schemas.py
[0514] tldw_Server_API/app/api/v1/schemas/flashcards.py
[0519] tldw_Server_API/app/api/v1/schemas/items_schemas.py
[0520] tldw_Server_API/app/api/v1/schemas/kanban_schemas.py
[0533] tldw_Server_API/app/api/v1/schemas/notes_graph.py
[0534] tldw_Server_API/app/api/v1/schemas/notes_moodboards.py
[0535] tldw_Server_API/app/api/v1/schemas/notes_schemas.py
[0536] tldw_Server_API/app/api/v1/schemas/notes_studio.py
[0537] tldw_Server_API/app/api/v1/schemas/notes_tasks_schemas.py
[0541] tldw_Server_API/app/api/v1/schemas/outputs_schemas.py
[0542] tldw_Server_API/app/api/v1/schemas/outputs_templates_schemas.py
[0556] tldw_Server_API/app/api/v1/schemas/quizzes.py
[0559] tldw_Server_API/app/api/v1/schemas/reading_highlights_schemas.py
[0560] tldw_Server_API/app/api/v1/schemas/reading_progress.py
[0561] tldw_Server_API/app/api/v1/schemas/reading_schemas.py
[0562] tldw_Server_API/app/api/v1/schemas/reminders_schemas.py
[0574] tldw_Server_API/app/api/v1/schemas/slides_schemas.py
[0576] tldw_Server_API/app/api/v1/schemas/study_packs.py
[0577] tldw_Server_API/app/api/v1/schemas/study_suggestions.py
[0600] tldw_Server_API/app/api/v1/schemas/workspace_schemas.py
[0602] tldw_Server_API/app/api/v1/schemas/writing_manuscript_schemas.py
[0603] tldw_Server_API/app/api/v1/schemas/writing_schemas.py
```


## MCP (199)

### core/MCP_unified

```text
[1583] tldw_Server_API/app/core/MCP_unified/__init__.py
[1584] tldw_Server_API/app/core/MCP_unified/adapters/__init__.py
[1585] tldw_Server_API/app/core/MCP_unified/adapters/tldw_policy.py
[1586] tldw_Server_API/app/core/MCP_unified/adapters/tldw_runtime.py
[1587] tldw_Server_API/app/core/MCP_unified/auth/__init__.py
[1588] tldw_Server_API/app/core/MCP_unified/auth/authnz_rbac.py
[1589] tldw_Server_API/app/core/MCP_unified/auth/jwt_manager.py
[1590] tldw_Server_API/app/core/MCP_unified/auth/rate_limiter.py
[1591] tldw_Server_API/app/core/MCP_unified/auth/rbac.py
[1592] tldw_Server_API/app/core/MCP_unified/browser_cdp/__init__.py
[1593] tldw_Server_API/app/core/MCP_unified/browser_cdp/client.py
[1594] tldw_Server_API/app/core/MCP_unified/catalog_loader.py
[1595] tldw_Server_API/app/core/MCP_unified/command_runtime/__init__.py
[1596] tldw_Server_API/app/core/MCP_unified/command_runtime/adapters.py
[1597] tldw_Server_API/app/core/MCP_unified/command_runtime/executor.py
[1598] tldw_Server_API/app/core/MCP_unified/command_runtime/models.py
[1599] tldw_Server_API/app/core/MCP_unified/command_runtime/parser.py
[1600] tldw_Server_API/app/core/MCP_unified/command_runtime/presentation.py
[1601] tldw_Server_API/app/core/MCP_unified/command_runtime/registry.py
[1602] tldw_Server_API/app/core/MCP_unified/config.py
[1603] tldw_Server_API/app/core/MCP_unified/docker/Dockerfile
[1604] tldw_Server_API/app/core/MCP_unified/docker/entrypoint.sh
[1605] tldw_Server_API/app/core/MCP_unified/environment.py
[1606] tldw_Server_API/app/core/MCP_unified/external_servers/__init__.py
[1607] tldw_Server_API/app/core/MCP_unified/external_servers/config_schema.py
[1608] tldw_Server_API/app/core/MCP_unified/external_servers/manager.py
[1609] tldw_Server_API/app/core/MCP_unified/external_servers/transports/__init__.py
[1610] tldw_Server_API/app/core/MCP_unified/external_servers/transports/base.py
[1611] tldw_Server_API/app/core/MCP_unified/external_servers/transports/stdio_adapter.py
[1612] tldw_Server_API/app/core/MCP_unified/external_servers/transports/websocket_adapter.py
[1613] tldw_Server_API/app/core/MCP_unified/governance_packs/__init__.py
[1614] tldw_Server_API/app/core/MCP_unified/governance_packs/fixtures.py
[1615] tldw_Server_API/app/core/MCP_unified/governance_packs/models.py
[1616] tldw_Server_API/app/core/MCP_unified/governance_packs/normalize.py
[1617] tldw_Server_API/app/core/MCP_unified/governance_packs/opa_bundle.py
[1618] tldw_Server_API/app/core/MCP_unified/governance_packs/validation.py
[1619] tldw_Server_API/app/core/MCP_unified/interfaces/__init__.py
[1620] tldw_Server_API/app/core/MCP_unified/interfaces/policy.py
[1621] tldw_Server_API/app/core/MCP_unified/interfaces/runtime.py
[1622] tldw_Server_API/app/core/MCP_unified/interfaces/storage.py
[1623] tldw_Server_API/app/core/MCP_unified/jsonrpc_transport.py
[1624] tldw_Server_API/app/core/MCP_unified/modules/__init__.py
[1625] tldw_Server_API/app/core/MCP_unified/modules/base.py
[1626] tldw_Server_API/app/core/MCP_unified/modules/disk_space.py
[1627] tldw_Server_API/app/core/MCP_unified/modules/implementations/browser_cdp_module.py
[1628] tldw_Server_API/app/core/MCP_unified/modules/implementations/characters_module.py
[1629] tldw_Server_API/app/core/MCP_unified/modules/implementations/chats_module.py
[1630] tldw_Server_API/app/core/MCP_unified/modules/implementations/codegraph_module.py
[1631] tldw_Server_API/app/core/MCP_unified/modules/implementations/external_federation_module.py
[1632] tldw_Server_API/app/core/MCP_unified/modules/implementations/filesystem_diff.py
[1633] tldw_Server_API/app/core/MCP_unified/modules/implementations/filesystem_locks.py
[1634] tldw_Server_API/app/core/MCP_unified/modules/implementations/filesystem_module.py
[1635] tldw_Server_API/app/core/MCP_unified/modules/implementations/filesystem_receipts.py
[1636] tldw_Server_API/app/core/MCP_unified/modules/implementations/flashcards_module.py
[1637] tldw_Server_API/app/core/MCP_unified/modules/implementations/git_module.py
[1638] tldw_Server_API/app/core/MCP_unified/modules/implementations/governance_module.py
[1639] tldw_Server_API/app/core/MCP_unified/modules/implementations/kanban_module.py
[1640] tldw_Server_API/app/core/MCP_unified/modules/implementations/knowledge_module.py
[1641] tldw_Server_API/app/core/MCP_unified/modules/implementations/mcp_discovery_module.py
[1642] tldw_Server_API/app/core/MCP_unified/modules/implementations/media_module.py
[1643] tldw_Server_API/app/core/MCP_unified/modules/implementations/notes_module.py
[1644] tldw_Server_API/app/core/MCP_unified/modules/implementations/persona_visuals_module.py
[1645] tldw_Server_API/app/core/MCP_unified/modules/implementations/prompts_catalog.py
[1646] tldw_Server_API/app/core/MCP_unified/modules/implementations/prompts_module.py
[1647] tldw_Server_API/app/core/MCP_unified/modules/implementations/quizzes_module.py
[1648] tldw_Server_API/app/core/MCP_unified/modules/implementations/run_command_module.py
[1649] tldw_Server_API/app/core/MCP_unified/modules/implementations/sandbox_module.py
[1650] tldw_Server_API/app/core/MCP_unified/modules/implementations/slides_module.py
[1651] tldw_Server_API/app/core/MCP_unified/modules/implementations/template_module.py
[1652] tldw_Server_API/app/core/MCP_unified/modules/implementations/web_cache.py
[1653] tldw_Server_API/app/core/MCP_unified/modules/implementations/web_fetch_module.py
[1654] tldw_Server_API/app/core/MCP_unified/modules/implementations/web_rate_limit.py
[1655] tldw_Server_API/app/core/MCP_unified/modules/implementations/web_research_module.py
[1656] tldw_Server_API/app/core/MCP_unified/modules/implementations/web_search_module.py
[1657] tldw_Server_API/app/core/MCP_unified/modules/implementations/web_tool_base.py
[1658] tldw_Server_API/app/core/MCP_unified/modules/registry.py
[1659] tldw_Server_API/app/core/MCP_unified/monitoring/metrics.py
[1660] tldw_Server_API/app/core/MCP_unified/persona_scope.py
[1661] tldw_Server_API/app/core/MCP_unified/protocol.py
[1662] tldw_Server_API/app/core/MCP_unified/protocol_types.py
[1663] tldw_Server_API/app/core/MCP_unified/security/ip_filter.py
[1664] tldw_Server_API/app/core/MCP_unified/security/request_guards.py
[1665] tldw_Server_API/app/core/MCP_unified/server.py
[1666] tldw_Server_API/app/core/MCP_unified/tool_execution/__init__.py
[1667] tldw_Server_API/app/core/MCP_unified/tool_execution/coordinator.py
[1668] tldw_Server_API/app/core/MCP_unified/tool_execution/dependencies.py
[1669] tldw_Server_API/app/core/MCP_unified/tool_execution/hooks.py
[1670] tldw_Server_API/app/core/MCP_unified/tool_execution/models.py
[1671] tldw_Server_API/app/core/MCP_unified/tool_execution/reporting.py
[1672] tldw_Server_API/app/core/MCP_unified/tool_execution/runtime.py
[1673] tldw_Server_API/app/core/MCP_unified/tool_execution/security.py
[1674] tldw_Server_API/app/core/MCP_unified/tool_observability.py
```

### packaged MCP runtime

```text
[0024] apps/mcp-unified/src/mcp_unified/__init__.py
[0025] apps/mcp-unified/src/mcp_unified/federation/__init__.py
[0026] apps/mcp-unified/src/mcp_unified/federation/catalog_loader.py
[0027] apps/mcp-unified/src/mcp_unified/federation/config_schema.py
[0028] apps/mcp-unified/src/mcp_unified/federation/installers.py
[0029] apps/mcp-unified/src/mcp_unified/federation/manager.py
[0030] apps/mcp-unified/src/mcp_unified/federation/models.py
[0031] apps/mcp-unified/src/mcp_unified/federation/process_policy.py
[0032] apps/mcp-unified/src/mcp_unified/federation/stdio_transport.py
[0033] apps/mcp-unified/src/mcp_unified/federation/transports.py
[0034] apps/mcp-unified/src/mcp_unified/filesystem_locks/__init__.py
[0035] apps/mcp-unified/src/mcp_unified/filesystem_locks/memory.py
[0036] apps/mcp-unified/src/mcp_unified/filesystem_locks/models.py
[0037] apps/mcp-unified/src/mcp_unified/filesystem_locks/sqlite.py
[0038] apps/mcp-unified/src/mcp_unified/gateway/__init__.py
[0039] apps/mcp-unified/src/mcp_unified/gateway/admin_auth.py
[0040] apps/mcp-unified/src/mcp_unified/gateway/bootstrap.py
[0041] apps/mcp-unified/src/mcp_unified/gateway/cli.py
[0042] apps/mcp-unified/src/mcp_unified/gateway/config.py
[0043] apps/mcp-unified/src/mcp_unified/gateway/credential_grants.py
[0044] apps/mcp-unified/src/mcp_unified/gateway/external_registry.py
[0045] apps/mcp-unified/src/mcp_unified/gateway/external_runtime.py
[0046] apps/mcp-unified/src/mcp_unified/gateway/external_runtime_adapter.py
[0047] apps/mcp-unified/src/mcp_unified/gateway/fastapi.py
[0048] apps/mcp-unified/src/mcp_unified/gateway/jsonrpc.py
[0049] apps/mcp-unified/src/mcp_unified/gateway/lifecycle.py
[0050] apps/mcp-unified/src/mcp_unified/gateway/policy_explain.py
[0051] apps/mcp-unified/src/mcp_unified/gateway/policy_grants.py
[0052] apps/mcp-unified/src/mcp_unified/gateway/policy_simulation.py
[0053] apps/mcp-unified/src/mcp_unified/gateway/profile_governance.py
[0054] apps/mcp-unified/src/mcp_unified/gateway/profile_runtime.py
[0055] apps/mcp-unified/src/mcp_unified/gateway/profiles.py
[0056] apps/mcp-unified/src/mcp_unified/gateway/remote_admin.py
[0057] apps/mcp-unified/src/mcp_unified/gateway/runtime.py
[0058] apps/mcp-unified/src/mcp_unified/gateway/snapshots.py
[0059] apps/mcp-unified/src/mcp_unified/gateway/stdio.py
[0060] apps/mcp-unified/src/mcp_unified/gateway/tool_discovery.py
[0061] apps/mcp-unified/src/mcp_unified/gateway/tool_use_reporting.py
[0062] apps/mcp-unified/src/mcp_unified/interfaces/__init__.py
[0063] apps/mcp-unified/src/mcp_unified/interfaces/file_policy_actions.py
[0064] apps/mcp-unified/src/mcp_unified/interfaces/path_scope.py
[0065] apps/mcp-unified/src/mcp_unified/interfaces/policy.py
[0066] apps/mcp-unified/src/mcp_unified/interfaces/runtime.py
[0067] apps/mcp-unified/src/mcp_unified/interfaces/storage.py
[0068] apps/mcp-unified/src/mcp_unified/package_metadata.py
[0069] apps/mcp-unified/src/mcp_unified/policy_grants/__init__.py
[0070] apps/mcp-unified/src/mcp_unified/policy_grants/memory.py
[0071] apps/mcp-unified/src/mcp_unified/policy_grants/models.py
[0072] apps/mcp-unified/src/mcp_unified/policy_grants/sqlite.py
[0073] apps/mcp-unified/src/mcp_unified/profiles/__init__.py
[0074] apps/mcp-unified/src/mcp_unified/profiles/decisions.py
[0075] apps/mcp-unified/src/mcp_unified/profiles/defaults.py
[0076] apps/mcp-unified/src/mcp_unified/profiles/models.py
[0077] apps/mcp-unified/src/mcp_unified/profiles/path_grants.py
[0078] apps/mcp-unified/src/mcp_unified/profiles/permission_rules.py
[0079] apps/mcp-unified/src/mcp_unified/profiles/presets.py
[0080] apps/mcp-unified/src/mcp_unified/profiles/resolution.py
[0081] apps/mcp-unified/src/mcp_unified/profiles/resolver.py
[0082] apps/mcp-unified/src/mcp_unified/profiles/store.py
[0083] apps/mcp-unified/src/mcp_unified/profiles/subjects.py
[0084] apps/mcp-unified/src/mcp_unified/profiles/tooling.py
[0085] apps/mcp-unified/src/mcp_unified/smoke/__init__.py
[0086] apps/mcp-unified/src/mcp_unified/smoke/cli.py
[0087] apps/mcp-unified/src/mcp_unified/smoke/client.py
[0088] apps/mcp-unified/src/mcp_unified/smoke/exceptions.py
[0089] apps/mcp-unified/src/mcp_unified/smoke/fixtures.py
[0090] apps/mcp-unified/src/mcp_unified/smoke/real_llm.py
[0091] apps/mcp-unified/src/mcp_unified/smoke/reporting.py
[0092] apps/mcp-unified/src/mcp_unified/smoke/scenarios.py
[0093] apps/mcp-unified/src/mcp_unified/smoke/transports.py
[0094] apps/mcp-unified/src/mcp_unified/smoke/types.py
[0095] apps/mcp-unified/src/mcp_unified/storage/__init__.py
[0096] apps/mcp-unified/src/mcp_unified/storage/models.py
[0097] apps/mcp-unified/src/mcp_unified/storage/sqlite.py
[0098] apps/mcp-unified/src/mcp_unified/tool_hooks/__init__.py
[0099] apps/mcp-unified/src/mcp_unified/tool_hooks/manager.py
[0100] apps/mcp-unified/src/mcp_unified/tool_hooks/models.py
[0101] apps/mcp-unified/src/mcp_unified/tool_use_reporting/__init__.py
[0102] apps/mcp-unified/src/mcp_unified/tool_use_reporting/builders.py
[0103] apps/mcp-unified/src/mcp_unified/tool_use_reporting/models.py
[0104] apps/mcp-unified/src/mcp_unified/tool_use_reporting/recorder.py
[0105] apps/mcp-unified/src/mcp_unified/tool_use_reporting/reporting.py
[0106] apps/mcp-unified/src/mcp_unified/tool_use_reporting/sanitization.py
[0107] apps/mcp-unified/src/mcp_unified/tool_use_reporting/sqlite.py
[0108] apps/mcp-unified/src/mcp_unified/tool_use_reporting/store.py
```

### services and workers

```text
[2616] tldw_Server_API/app/services/mcp_credential_broker_service.py
[2617] tldw_Server_API/app/services/mcp_hub_approval_service.py
[2618] tldw_Server_API/app/services/mcp_hub_capability_adapter_service.py
[2619] tldw_Server_API/app/services/mcp_hub_capability_resolution_service.py
[2620] tldw_Server_API/app/services/mcp_hub_external_access_resolver.py
[2621] tldw_Server_API/app/services/mcp_hub_external_auth_service.py
[2622] tldw_Server_API/app/services/mcp_hub_external_legacy_inventory.py
[2623] tldw_Server_API/app/services/mcp_hub_external_registry_service.py
[2624] tldw_Server_API/app/services/mcp_hub_governance_pack_distribution_service.py
[2625] tldw_Server_API/app/services/mcp_hub_governance_pack_service.py
[2626] tldw_Server_API/app/services/mcp_hub_governance_pack_trust_service.py
[2627] tldw_Server_API/app/services/mcp_hub_multi_root_path_service.py
[2628] tldw_Server_API/app/services/mcp_hub_path_enforcement_service.py
[2629] tldw_Server_API/app/services/mcp_hub_path_scope_service.py
[2630] tldw_Server_API/app/services/mcp_hub_policy_resolver.py
[2631] tldw_Server_API/app/services/mcp_hub_service.py
[2632] tldw_Server_API/app/services/mcp_hub_tool_registry.py
[2633] tldw_Server_API/app/services/mcp_hub_workspace_root_resolver.py
```

### v1/endpoints

```text
[0321] tldw_Server_API/app/api/v1/endpoints/mcp_catalogs_manage.py
[0322] tldw_Server_API/app/api/v1/endpoints/mcp_hub_management.py
[0323] tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py
```

### v1/schemas

```text
[0523] tldw_Server_API/app/api/v1/schemas/mcp_hub_schemas.py
```


## Media, ingestion and documents (229)

### core/Chunking

```text
[0890] tldw_Server_API/app/core/Chunking/__init__.py
[0891] tldw_Server_API/app/core/Chunking/async_chunker.py
[0892] tldw_Server_API/app/core/Chunking/auto_boundary_assistant.py
[0893] tldw_Server_API/app/core/Chunking/auto_planner.py
[0894] tldw_Server_API/app/core/Chunking/base.py
[0895] tldw_Server_API/app/core/Chunking/chunker.py
[0896] tldw_Server_API/app/core/Chunking/constants.py
[0897] tldw_Server_API/app/core/Chunking/exceptions.py
[0898] tldw_Server_API/app/core/Chunking/multilingual.py
[0899] tldw_Server_API/app/core/Chunking/regex_safety.py
[0900] tldw_Server_API/app/core/Chunking/security_logger.py
[0901] tldw_Server_API/app/core/Chunking/splitters/__init__.py
[0902] tldw_Server_API/app/core/Chunking/splitters/blingfire.py
[0903] tldw_Server_API/app/core/Chunking/splitters/regex.py
[0904] tldw_Server_API/app/core/Chunking/strategies/__init__.py
[0905] tldw_Server_API/app/core/Chunking/strategies/code.py
[0906] tldw_Server_API/app/core/Chunking/strategies/code_ast.py
[0907] tldw_Server_API/app/core/Chunking/strategies/ebook_chapters.py
[0908] tldw_Server_API/app/core/Chunking/strategies/ebook_chapters_patch.py
[0909] tldw_Server_API/app/core/Chunking/strategies/fixed_size.py
[0910] tldw_Server_API/app/core/Chunking/strategies/json_xml.py
[0911] tldw_Server_API/app/core/Chunking/strategies/paragraphs.py
[0912] tldw_Server_API/app/core/Chunking/strategies/propositions.py
[0913] tldw_Server_API/app/core/Chunking/strategies/rolling_summarize.py
[0914] tldw_Server_API/app/core/Chunking/strategies/semantic.py
[0915] tldw_Server_API/app/core/Chunking/strategies/sentences.py
[0916] tldw_Server_API/app/core/Chunking/strategies/structure_aware.py
[0917] tldw_Server_API/app/core/Chunking/strategies/tokens.py
[0918] tldw_Server_API/app/core/Chunking/strategies/words.py
[0919] tldw_Server_API/app/core/Chunking/template_initialization.py
[0920] tldw_Server_API/app/core/Chunking/templates.py
[0921] tldw_Server_API/app/core/Chunking/utils/metrics.py
[0922] tldw_Server_API/app/core/Chunking/utils/proposition_eval.py
```

### core/CodeGraph

```text
[0948] tldw_Server_API/app/core/CodeGraph/__init__.py
[0949] tldw_Server_API/app/core/CodeGraph/config.py
[0950] tldw_Server_API/app/core/CodeGraph/context.py
[0951] tldw_Server_API/app/core/CodeGraph/dependencies.py
[0952] tldw_Server_API/app/core/CodeGraph/extractors/__init__.py
[0953] tldw_Server_API/app/core/CodeGraph/extractors/c_family_extractor.py
[0954] tldw_Server_API/app/core/CodeGraph/extractors/csharp_extractor.py
[0955] tldw_Server_API/app/core/CodeGraph/extractors/java_extractor.py
[0956] tldw_Server_API/app/core/CodeGraph/extractors/javascript_extractor.py
[0957] tldw_Server_API/app/core/CodeGraph/extractors/js_ts_imports.py
[0958] tldw_Server_API/app/core/CodeGraph/extractors/jvm_common.py
[0959] tldw_Server_API/app/core/CodeGraph/extractors/kotlin_extractor.py
[0960] tldw_Server_API/app/core/CodeGraph/extractors/python_extractor.py
[0961] tldw_Server_API/app/core/CodeGraph/extractors/tree_sitter_loader.py
[0962] tldw_Server_API/app/core/CodeGraph/extractors/typescript_extractor.py
[0963] tldw_Server_API/app/core/CodeGraph/indexer.py
[0964] tldw_Server_API/app/core/CodeGraph/jobs.py
[0965] tldw_Server_API/app/core/CodeGraph/jobs_worker.py
[0966] tldw_Server_API/app/core/CodeGraph/language_registry.py
[0967] tldw_Server_API/app/core/CodeGraph/models.py
[0968] tldw_Server_API/app/core/CodeGraph/repository.py
[0969] tldw_Server_API/app/core/CodeGraph/resolver.py
[0970] tldw_Server_API/app/core/CodeGraph/workspace.py
```

### core/Image_Generation

```text
[1367] tldw_Server_API/app/core/Image_Generation/__init__.py
[1368] tldw_Server_API/app/core/Image_Generation/adapter_registry.py
[1369] tldw_Server_API/app/core/Image_Generation/adapters/__init__.py
[1370] tldw_Server_API/app/core/Image_Generation/adapters/base.py
[1371] tldw_Server_API/app/core/Image_Generation/adapters/image_format_utils.py
[1372] tldw_Server_API/app/core/Image_Generation/adapters/modelstudio_image_adapter.py
[1373] tldw_Server_API/app/core/Image_Generation/adapters/novita_image_adapter.py
[1374] tldw_Server_API/app/core/Image_Generation/adapters/openrouter_image_adapter.py
[1375] tldw_Server_API/app/core/Image_Generation/adapters/stable_diffusion_cpp_adapter.py
[1376] tldw_Server_API/app/core/Image_Generation/adapters/swarmui_adapter.py
[1377] tldw_Server_API/app/core/Image_Generation/adapters/together_image_adapter.py
[1378] tldw_Server_API/app/core/Image_Generation/capabilities.py
[1379] tldw_Server_API/app/core/Image_Generation/config.py
[1380] tldw_Server_API/app/core/Image_Generation/exceptions.py
[1381] tldw_Server_API/app/core/Image_Generation/listing.py
[1382] tldw_Server_API/app/core/Image_Generation/prompt_refinement.py
[1383] tldw_Server_API/app/core/Image_Generation/reference_images.py
```

### core/Ingestion_Media_Processing

```text
[1390] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/ARCHIVE/Desktop_Live_Audio_Samples.py
[1391] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/ARCHIVE/Diarization_Lib.py
[1392] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/ARCHIVE/Diarization_Lib_v2.py
[1393] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Buffered_Transcription.py
[1394] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Custom_Vocabulary.py
[1395] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Files.py
[1396] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Live_Transcription_Nemo.py
[1397] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Streaming_Insights.py
[1398] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Streaming_Parakeet.py
[1399] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Streaming_Unified.py
[1400] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Transcription_External_Provider.py
[1401] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Transcription_Lib.py
[1402] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Transcription_Nemo.py
[1403] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Transcription_Parakeet_MLX.py
[1404] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Transcription_Parakeet_ONNX.py
[1405] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Transcription_Qwen3ASR.py
[1406] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Audio_Transcription_VibeVoice.py
[1407] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Diarization_Lib.py
[1408] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Diarization_Nemo_Multitalk.py
[1409] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Parakeet_Core_Streaming/buffer.py
[1410] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Parakeet_Core_Streaming/config.py
[1411] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Parakeet_Core_Streaming/transcriber.py
[1412] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Parakeet_Core_Streaming/ws_server.py
[1413] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/Transcript_TreeSegmentation.py
[1414] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/VAD_Lib.py
[1415] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/__init__.py
[1416] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/model_utils.py
[1417] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/numpy_compat.py
[1418] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/stt_policy.py
[1419] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/stt_provider_adapter.py
[1420] tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/ws_control_protocol.py
[1421] tldw_Server_API/app/core/Ingestion_Media_Processing/Books/Book_Processing_Lib.py
[1422] tldw_Server_API/app/core/Ingestion_Media_Processing/Books/__init__.py
[1423] tldw_Server_API/app/core/Ingestion_Media_Processing/Email/Email_Processing_Lib.py
[1424] tldw_Server_API/app/core/Ingestion_Media_Processing/MediaWiki/Media_Wiki.py
[1425] tldw_Server_API/app/core/Ingestion_Media_Processing/Media_Update_lib.py
[1426] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/__init__.py
[1427] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/backends/chatllm_ocr.py
[1428] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/backends/deepseek_ocr.py
[1429] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/backends/dolphin_ocr.py
[1430] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/backends/dots_ocr.py
[1431] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/backends/hunyuan_ocr.py
[1432] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/backends/llamacpp_ocr.py
[1433] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/backends/nemotron_parse.py
[1434] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/backends/points_reader.py
[1435] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/backends/tesseract_cli.py
[1436] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/base.py
[1437] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/registry.py
[1438] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/runtime_support.py
[1439] tldw_Server_API/app/core/Ingestion_Media_Processing/OCR/types.py
[1440] tldw_Server_API/app/core/Ingestion_Media_Processing/PDF/PDF_Processing_Lib.py
[1441] tldw_Server_API/app/core/Ingestion_Media_Processing/PDF/mineru_adapter.py
[1442] tldw_Server_API/app/core/Ingestion_Media_Processing/Plaintext/Plaintext_Files.py
[1443] tldw_Server_API/app/core/Ingestion_Media_Processing/Plaintext/__init__.py
[1444] tldw_Server_API/app/core/Ingestion_Media_Processing/Upload_Sink.py
[1445] tldw_Server_API/app/core/Ingestion_Media_Processing/VLM/__init__.py
[1446] tldw_Server_API/app/core/Ingestion_Media_Processing/VLM/backends/docling_vlm.py
[1447] tldw_Server_API/app/core/Ingestion_Media_Processing/VLM/backends/hf_table_transformer.py
[1448] tldw_Server_API/app/core/Ingestion_Media_Processing/VLM/base.py
[1449] tldw_Server_API/app/core/Ingestion_Media_Processing/VLM/registry.py
[1450] tldw_Server_API/app/core/Ingestion_Media_Processing/Video/Video_DL_Ingestion_Lib.py
[1451] tldw_Server_API/app/core/Ingestion_Media_Processing/Video/__init__.py
[1452] tldw_Server_API/app/core/Ingestion_Media_Processing/Video/playlist_preflight.py
[1453] tldw_Server_API/app/core/Ingestion_Media_Processing/XML_Ingestion_Lib.py
[1454] tldw_Server_API/app/core/Ingestion_Media_Processing/__init__.py
[1455] tldw_Server_API/app/core/Ingestion_Media_Processing/audio_batch.py
[1456] tldw_Server_API/app/core/Ingestion_Media_Processing/chunking_options.py
[1457] tldw_Server_API/app/core/Ingestion_Media_Processing/code_utils.py
[1458] tldw_Server_API/app/core/Ingestion_Media_Processing/download_utils.py
[1459] tldw_Server_API/app/core/Ingestion_Media_Processing/input_sourcing.py
[1460] tldw_Server_API/app/core/Ingestion_Media_Processing/models/pyannote_diarization_config.yaml
[1461] tldw_Server_API/app/core/Ingestion_Media_Processing/path_utils.py
[1462] tldw_Server_API/app/core/Ingestion_Media_Processing/persistence.py
[1463] tldw_Server_API/app/core/Ingestion_Media_Processing/pipeline.py
[1464] tldw_Server_API/app/core/Ingestion_Media_Processing/result_normalization.py
[1465] tldw_Server_API/app/core/Ingestion_Media_Processing/transcription_models.py
[1466] tldw_Server_API/app/core/Ingestion_Media_Processing/video_batch.py
[1467] tldw_Server_API/app/core/Ingestion_Media_Processing/visual_ingestion.py
```

### core/Ingestion_Sources

```text
[1468] tldw_Server_API/app/core/Ingestion_Sources/__init__.py
[1469] tldw_Server_API/app/core/Ingestion_Sources/access_policy.py
[1470] tldw_Server_API/app/core/Ingestion_Sources/archive_snapshot.py
[1471] tldw_Server_API/app/core/Ingestion_Sources/diffing.py
[1472] tldw_Server_API/app/core/Ingestion_Sources/git_repository.py
[1473] tldw_Server_API/app/core/Ingestion_Sources/jobs.py
[1474] tldw_Server_API/app/core/Ingestion_Sources/local_directory.py
[1475] tldw_Server_API/app/core/Ingestion_Sources/models.py
[1476] tldw_Server_API/app/core/Ingestion_Sources/service.py
[1477] tldw_Server_API/app/core/Ingestion_Sources/sinks/__init__.py
[1478] tldw_Server_API/app/core/Ingestion_Sources/sinks/media_sink.py
[1479] tldw_Server_API/app/core/Ingestion_Sources/sinks/notes_sink.py
```

### services and workers

```text
[2586] tldw_Server_API/app/services/document_processing_service.py
[2587] tldw_Server_API/app/services/ebook_processing_service.py
[2591] tldw_Server_API/app/services/ingestion_sources_cleanup_service.py
[2592] tldw_Server_API/app/services/ingestion_sources_scheduler.py
[2593] tldw_Server_API/app/services/ingestion_sources_worker.py
[2634] tldw_Server_API/app/services/media_files_cleanup_service.py
[2635] tldw_Server_API/app/services/media_ingest_jobs_worker.py
[2642] tldw_Server_API/app/services/podcast_processing_service.py
[2759] tldw_Server_API/app/services/xml_processing_service.py
```

### v1/API_Deps

```text
[0188] tldw_Server_API/app/api/v1/API_Deps/media_add_deps.py
[0189] tldw_Server_API/app/api/v1/API_Deps/media_code_deps.py
[0190] tldw_Server_API/app/api/v1/API_Deps/media_mediawiki_deps.py
[0191] tldw_Server_API/app/api/v1/API_Deps/media_processing_deps.py
```

### v1/endpoints

```text
[0271] tldw_Server_API/app/api/v1/endpoints/chunking.py
[0272] tldw_Server_API/app/api/v1/endpoints/chunking_templates.py
[0304] tldw_Server_API/app/api/v1/endpoints/ingestion_sources.py
[0324] tldw_Server_API/app/api/v1/endpoints/media/__init__.py
[0325] tldw_Server_API/app/api/v1/endpoints/media/add.py
[0326] tldw_Server_API/app/api/v1/endpoints/media/collections.py
[0327] tldw_Server_API/app/api/v1/endpoints/media/debug.py
[0328] tldw_Server_API/app/api/v1/endpoints/media/deprecation_signals.py
[0329] tldw_Server_API/app/api/v1/endpoints/media/document_annotations.py
[0330] tldw_Server_API/app/api/v1/endpoints/media/document_figures.py
[0331] tldw_Server_API/app/api/v1/endpoints/media/document_insights.py
[0332] tldw_Server_API/app/api/v1/endpoints/media/document_outline.py
[0333] tldw_Server_API/app/api/v1/endpoints/media/document_references.py
[0334] tldw_Server_API/app/api/v1/endpoints/media/file.py
[0335] tldw_Server_API/app/api/v1/endpoints/media/ingest_jobs.py
[0336] tldw_Server_API/app/api/v1/endpoints/media/ingest_web_content.py
[0337] tldw_Server_API/app/api/v1/endpoints/media/input_contracts.py
[0338] tldw_Server_API/app/api/v1/endpoints/media/item.py
[0339] tldw_Server_API/app/api/v1/endpoints/media/listing.py
[0340] tldw_Server_API/app/api/v1/endpoints/media/navigation.py
[0341] tldw_Server_API/app/api/v1/endpoints/media/playlist_preflight.py
[0342] tldw_Server_API/app/api/v1/endpoints/media/process_audios.py
[0343] tldw_Server_API/app/api/v1/endpoints/media/process_code.py
[0344] tldw_Server_API/app/api/v1/endpoints/media/process_documents.py
[0345] tldw_Server_API/app/api/v1/endpoints/media/process_ebooks.py
[0346] tldw_Server_API/app/api/v1/endpoints/media/process_emails.py
[0347] tldw_Server_API/app/api/v1/endpoints/media/process_mediawiki.py
[0348] tldw_Server_API/app/api/v1/endpoints/media/process_pdfs.py
[0349] tldw_Server_API/app/api/v1/endpoints/media/process_videos.py
[0350] tldw_Server_API/app/api/v1/endpoints/media/process_web_scraping.py
[0351] tldw_Server_API/app/api/v1/endpoints/media/reading_progress.py
[0352] tldw_Server_API/app/api/v1/endpoints/media/reprocess.py
[0353] tldw_Server_API/app/api/v1/endpoints/media/transcription_models.py
[0354] tldw_Server_API/app/api/v1/endpoints/media/versions.py
[0355] tldw_Server_API/app/api/v1/endpoints/media_embeddings.py
[0356] tldw_Server_API/app/api/v1/endpoints/media_navigation_policy.py
[0367] tldw_Server_API/app/api/v1/endpoints/ocr.py
[0431] tldw_Server_API/app/api/v1/endpoints/vlm.py
```

### v1/schemas

```text
[0489] tldw_Server_API/app/api/v1/schemas/chunking_schema.py
[0490] tldw_Server_API/app/api/v1/schemas/chunking_templates_schemas.py
[0500] tldw_Server_API/app/api/v1/schemas/document_annotations.py
[0501] tldw_Server_API/app/api/v1/schemas/document_figures.py
[0502] tldw_Server_API/app/api/v1/schemas/document_generator_schemas.py
[0503] tldw_Server_API/app/api/v1/schemas/document_insights.py
[0504] tldw_Server_API/app/api/v1/schemas/document_outline.py
[0505] tldw_Server_API/app/api/v1/schemas/document_references.py
[0517] tldw_Server_API/app/api/v1/schemas/ingestion_sources.py
[0524] tldw_Server_API/app/api/v1/schemas/media_collections.py
[0525] tldw_Server_API/app/api/v1/schemas/media_navigation_schemas.py
[0526] tldw_Server_API/app/api/v1/schemas/media_playlist_preflight.py
[0527] tldw_Server_API/app/api/v1/schemas/media_request_models.py
[0528] tldw_Server_API/app/api/v1/schemas/media_response_models.py
[0538] tldw_Server_API/app/api/v1/schemas/ocr_schemas.py
```


## Operations and shared infrastructure (499)

### API registration and utilities

```text
[0166] tldw_Server_API/app/api/__init__.py
[0199] tldw_Server_API/app/api/v1/__init__.py
[0450] tldw_Server_API/app/api/v1/router_groups/__init__.py
[0451] tldw_Server_API/app/api/v1/router_groups/admin.py
[0452] tldw_Server_API/app/api/v1/router_groups/conditional.py
[0453] tldw_Server_API/app/api/v1/router_groups/content.py
[0454] tldw_Server_API/app/api/v1/router_groups/core.py
[0455] tldw_Server_API/app/api/v1/router_groups/factories.py
[0456] tldw_Server_API/app/api/v1/router_groups/minimal.py
[0457] tldw_Server_API/app/api/v1/router_groups/selection.py
[0458] tldw_Server_API/app/api/v1/router_groups/spec.py
[0459] tldw_Server_API/app/api/v1/router_registry.py
[0604] tldw_Server_API/app/api/v1/utils/__init__.py
[0605] tldw_Server_API/app/api/v1/utils/cache.py
[0606] tldw_Server_API/app/api/v1/utils/datetime_utils.py
[0607] tldw_Server_API/app/api/v1/utils/deprecation.py
[0608] tldw_Server_API/app/api/v1/utils/exception_handlers.py
[0609] tldw_Server_API/app/api/v1/utils/http_errors.py
[0610] tldw_Server_API/app/api/v1/utils/pagination.py
[0611] tldw_Server_API/app/api/v1/utils/profile_errors.py
[0612] tldw_Server_API/app/api/v1/utils/prototype_error_contract.py
[0613] tldw_Server_API/app/api/v1/utils/rag_cache.py
[0614] tldw_Server_API/app/api/v1/utils/request_parsing.py
[0615] tldw_Server_API/app/api/v1/utils/response_envelope.py
[0616] tldw_Server_API/app/api/v2/__init__.py
[0619] tldw_Server_API/app/api/v2/router.py
```

### API_Deps

```text
[0176] tldw_Server_API/app/api/v1/API_Deps/__init__.py
```

### configuration, migrations and runtime templates

```text
[0111] tldw_Server_API/Config_Files/Prompts/audio.prompts.yaml
[0112] tldw_Server_API/Config_Files/Prompts/chat.prompts.yaml
[0113] tldw_Server_API/Config_Files/Prompts/chunking.prompts.yaml
[0114] tldw_Server_API/Config_Files/Prompts/document.prompts.yaml
[0115] tldw_Server_API/Config_Files/Prompts/embeddings.prompts.yaml
[0116] tldw_Server_API/Config_Files/Prompts/ingestion.prompts.yaml
[0117] tldw_Server_API/Config_Files/Prompts/rag.prompts.yaml
[0118] tldw_Server_API/Config_Files/Prompts/summarization.prompts.yaml
[0119] tldw_Server_API/Config_Files/Prompts/webscraping.prompts.yaml
[0120] tldw_Server_API/Config_Files/acp_runner_home/.tldw-agent/config.yaml
[0121] tldw_Server_API/Config_Files/agents.yaml
[0122] tldw_Server_API/Config_Files/config.txt
[0123] tldw_Server_API/Config_Files/custom_scrapers.yaml
[0124] tldw_Server_API/Config_Files/embeddings_production_config.yaml
[0125] tldw_Server_API/Config_Files/evaluations_config.yaml
[0126] tldw_Server_API/Config_Files/mcp_modules.yaml
[0127] tldw_Server_API/Config_Files/mcp_server_catalog.yaml
[0128] tldw_Server_API/Config_Files/mcp_tool_categories.yaml
[0129] tldw_Server_API/Config_Files/mediawiki_import_config.yaml
[0130] tldw_Server_API/Config_Files/migrate_api_keys.py
[0131] tldw_Server_API/Config_Files/migrate_config.py
[0132] tldw_Server_API/Config_Files/model_pricing.json
[0133] tldw_Server_API/Config_Files/moderation_blocklist.txt
[0134] tldw_Server_API/Config_Files/moderation_user_overrides.json
[0135] tldw_Server_API/Config_Files/monitoring_watchlists.json
[0136] tldw_Server_API/Config_Files/openai_tts_mappings.json
[0137] tldw_Server_API/Config_Files/persona_archetypes/blank_canvas.yaml
[0138] tldw_Server_API/Config_Files/persona_archetypes/project_manager.yaml
[0139] tldw_Server_API/Config_Files/persona_archetypes/research_assistant.yaml
[0140] tldw_Server_API/Config_Files/persona_archetypes/roleplayer.yaml
[0141] tldw_Server_API/Config_Files/persona_archetypes/study_buddy.yaml
[0142] tldw_Server_API/Config_Files/persona_archetypes/writing_coach.yaml
[0143] tldw_Server_API/Config_Files/privilege_catalog.yaml
[0144] tldw_Server_API/Config_Files/prometheus.yml
[0145] tldw_Server_API/Config_Files/resource_governor_policies.yaml
[0146] tldw_Server_API/Config_Files/sandbox/apparmor/tldw-sandbox.profile
[0147] tldw_Server_API/Config_Files/templates/watchlists/briefing_markdown.md
[0148] tldw_Server_API/Config_Files/templates/watchlists/daily_md.md
[0149] tldw_Server_API/Config_Files/templates/watchlists/daily_md_1.md
[0150] tldw_Server_API/Config_Files/templates/watchlists/daily_md_43c1628f.md
[0151] tldw_Server_API/Config_Files/templates/watchlists/grouped_briefing_markdown.md
[0152] tldw_Server_API/Config_Files/templates/watchlists/mece_markdown.md
[0153] tldw_Server_API/Config_Files/templates/watchlists/newsletter_html.html
[0154] tldw_Server_API/Config_Files/templates/watchlists/newsletter_markdown.md
[0155] tldw_Server_API/Config_Files/templates/watchlists/reading_digest_suggestions.html
[0156] tldw_Server_API/Config_Files/templates/watchlists/reading_digest_suggestions.md
[0157] tldw_Server_API/Config_Files/tts_phonemes.yaml
[0158] tldw_Server_API/Config_Files/tts_providers_config.yaml
[0159] tldw_Server_API/Config_Files/user_profile_catalog.yaml
[0160] tldw_Server_API/Config_Files/voice_commands.yaml
```

### core/Audit

```text
[0686] tldw_Server_API/app/core/Audit/__init__.py
[0687] tldw_Server_API/app/core/Audit/audit_shared_migration.py
[0688] tldw_Server_API/app/core/Audit/unified_audit_service.py
```

### core/Infrastructure

```text
[1384] tldw_Server_API/app/core/Infrastructure/__init__.py
[1385] tldw_Server_API/app/core/Infrastructure/circuit_breaker.py
[1386] tldw_Server_API/app/core/Infrastructure/distributed_lock.py
[1387] tldw_Server_API/app/core/Infrastructure/pool_metrics.py
[1388] tldw_Server_API/app/core/Infrastructure/provider_registry.py
[1389] tldw_Server_API/app/core/Infrastructure/redis_factory.py
```

### core/Logging

```text
[1579] tldw_Server_API/app/core/Logging/access_log_middleware.py
[1580] tldw_Server_API/app/core/Logging/json_log_formatter.py
[1581] tldw_Server_API/app/core/Logging/log_context.py
[1582] tldw_Server_API/app/core/Logging/system_log_buffer.py
```

### core/Metrics

```text
[1682] tldw_Server_API/app/core/Metrics/__init__.py
[1683] tldw_Server_API/app/core/Metrics/decorators.py
[1684] tldw_Server_API/app/core/Metrics/http_middleware.py
[1685] tldw_Server_API/app/core/Metrics/logger_config.py
[1686] tldw_Server_API/app/core/Metrics/metrics_logger.py
[1687] tldw_Server_API/app/core/Metrics/metrics_manager.py
[1688] tldw_Server_API/app/core/Metrics/stt_metrics.py
[1689] tldw_Server_API/app/core/Metrics/telemetry.py
[1690] tldw_Server_API/app/core/Metrics/traces.py
```

### core/Moderation

```text
[1691] tldw_Server_API/app/core/Moderation/__init__.py
[1692] tldw_Server_API/app/core/Moderation/category_taxonomy.py
[1693] tldw_Server_API/app/core/Moderation/conflict_resolution.py
[1694] tldw_Server_API/app/core/Moderation/family_wizard_materializer.py
[1695] tldw_Server_API/app/core/Moderation/governance_io.py
[1696] tldw_Server_API/app/core/Moderation/governance_utils.py
[1697] tldw_Server_API/app/core/Moderation/moderation_service.py
[1698] tldw_Server_API/app/core/Moderation/review_service.py
[1699] tldw_Server_API/app/core/Moderation/review_store.py
[1700] tldw_Server_API/app/core/Moderation/semantic_matcher.py
[1701] tldw_Server_API/app/core/Moderation/supervised_policy.py
```

### core/Monitoring

```text
[1702] tldw_Server_API/app/core/Monitoring/__init__.py
[1703] tldw_Server_API/app/core/Monitoring/notification_service.py
[1704] tldw_Server_API/app/core/Monitoring/self_monitoring_service.py
[1705] tldw_Server_API/app/core/Monitoring/topic_monitoring_service.py
```

### core/Prototype_Workspaces

```text
[1826] tldw_Server_API/app/core/Prototype_Workspaces/access.py
[1827] tldw_Server_API/app/core/Prototype_Workspaces/jobs.py
[1828] tldw_Server_API/app/core/Prototype_Workspaces/jobs_worker.py
[1829] tldw_Server_API/app/core/Prototype_Workspaces/models.py
[1830] tldw_Server_API/app/core/Prototype_Workspaces/preview_broker.py
[1831] tldw_Server_API/app/core/Prototype_Workspaces/service.py
```

### core/RateLimiting

```text
[1924] tldw_Server_API/app/core/RateLimiting/__init__.py
```

### core/Resource_Governance

```text
[1958] tldw_Server_API/app/core/Resource_Governance/__init__.py
[1959] tldw_Server_API/app/core/Resource_Governance/authnz_policy_store.py
[1960] tldw_Server_API/app/core/Resource_Governance/cost_units.py
[1961] tldw_Server_API/app/core/Resource_Governance/coverage_audit.py
[1962] tldw_Server_API/app/core/Resource_Governance/daily_caps.py
[1963] tldw_Server_API/app/core/Resource_Governance/deps.py
[1964] tldw_Server_API/app/core/Resource_Governance/governor.py
[1965] tldw_Server_API/app/core/Resource_Governance/governor_factory.py
[1966] tldw_Server_API/app/core/Resource_Governance/governor_redis.py
[1967] tldw_Server_API/app/core/Resource_Governance/metrics_rg.py
[1968] tldw_Server_API/app/core/Resource_Governance/middleware_simple.py
[1969] tldw_Server_API/app/core/Resource_Governance/policy_admin.py
[1970] tldw_Server_API/app/core/Resource_Governance/policy_loader.py
[1971] tldw_Server_API/app/core/Resource_Governance/policy_store.py
[1972] tldw_Server_API/app/core/Resource_Governance/seed_db_from_yaml.py
[1973] tldw_Server_API/app/core/Resource_Governance/seed_helpers.py
[1974] tldw_Server_API/app/core/Resource_Governance/tenant.py
```

### core/Security

```text
[2047] tldw_Server_API/app/core/Security/__init__.py
[2048] tldw_Server_API/app/core/Security/crypto.py
[2049] tldw_Server_API/app/core/Security/drain_gate_middleware.py
[2050] tldw_Server_API/app/core/Security/egress.py
[2051] tldw_Server_API/app/core/Security/middleware.py
[2052] tldw_Server_API/app/core/Security/request_id_middleware.py
[2053] tldw_Server_API/app/core/Security/safe_pickle.py
[2054] tldw_Server_API/app/core/Security/secret_manager.py
[2055] tldw_Server_API/app/core/Security/setup_access_guard.py
[2056] tldw_Server_API/app/core/Security/setup_csp.py
[2057] tldw_Server_API/app/core/Security/url_validation.py
```

### core/Setup

```text
[2058] tldw_Server_API/app/core/Setup/__init__.py
[2059] tldw_Server_API/app/core/Setup/audio_bundle_catalog.py
[2060] tldw_Server_API/app/core/Setup/audio_pack_service.py
[2061] tldw_Server_API/app/core/Setup/audio_profile_service.py
[2062] tldw_Server_API/app/core/Setup/audio_readiness_store.py
[2063] tldw_Server_API/app/core/Setup/first_chat_verifier.py
[2064] tldw_Server_API/app/core/Setup/first_run_models.py
[2065] tldw_Server_API/app/core/Setup/first_run_state.py
[2066] tldw_Server_API/app/core/Setup/install_manager.py
[2067] tldw_Server_API/app/core/Setup/install_schema.py
[2068] tldw_Server_API/app/core/Setup/provider_catalog.py
[2069] tldw_Server_API/app/core/Setup/provider_validation.py
[2070] tldw_Server_API/app/core/Setup/readiness_models.py
[2071] tldw_Server_API/app/core/Setup/readiness_profiles.py
[2072] tldw_Server_API/app/core/Setup/readiness_service.py
[2073] tldw_Server_API/app/core/Setup/readiness_store.py
[2074] tldw_Server_API/app/core/Setup/setup_manager.py
```

### core/Streaming

```text
[2110] tldw_Server_API/app/core/Streaming/__init__.py
[2111] tldw_Server_API/app/core/Streaming/phrase_chunker.py
[2112] tldw_Server_API/app/core/Streaming/speech_chat_service.py
[2113] tldw_Server_API/app/core/Streaming/streams.py
```

### core/Templating

```text
[2217] tldw_Server_API/app/core/Templating/__init__.py
[2218] tldw_Server_API/app/core/Templating/template_renderer.py
```

### core/Usage

```text
[2248] tldw_Server_API/app/core/Usage/__init__.py
[2249] tldw_Server_API/app/core/Usage/audio_quota.py
[2250] tldw_Server_API/app/core/Usage/llm_usage_normalizer.py
[2251] tldw_Server_API/app/core/Usage/pricing_catalog.py
[2252] tldw_Server_API/app/core/Usage/usage_tracker.py
```

### core/Utils

```text
[2266] tldw_Server_API/app/core/Utils/System_Checks_Lib.py
[2267] tldw_Server_API/app/core/Utils/Utils.py
[2268] tldw_Server_API/app/core/Utils/__init__.py
[2269] tldw_Server_API/app/core/Utils/chunked_image_processor.py
[2270] tldw_Server_API/app/core/Utils/common.py
[2271] tldw_Server_API/app/core/Utils/cpu_bound_handler.py
[2272] tldw_Server_API/app/core/Utils/executor_registry.py
[2273] tldw_Server_API/app/core/Utils/image_validation.py
[2274] tldw_Server_API/app/core/Utils/metadata_utils.py
[2275] tldw_Server_API/app/core/Utils/path_utils.py
[2276] tldw_Server_API/app/core/Utils/prompt_loader.py
[2277] tldw_Server_API/app/core/Utils/pydantic_compat.py
[2278] tldw_Server_API/app/core/Utils/tokenizer.py
[2279] tldw_Server_API/app/core/Utils/torch_import_guard.py
```

### core/config_sections

```text
[2503] tldw_Server_API/app/core/config_sections/__init__.py
[2504] tldw_Server_API/app/core/config_sections/audio.py
[2505] tldw_Server_API/app/core/config_sections/auth.py
[2506] tldw_Server_API/app/core/config_sections/chat.py
[2507] tldw_Server_API/app/core/config_sections/chunking.py
[2508] tldw_Server_API/app/core/config_sections/database.py
[2509] tldw_Server_API/app/core/config_sections/embeddings.py
[2510] tldw_Server_API/app/core/config_sections/jobs.py
[2511] tldw_Server_API/app/core/config_sections/logging.py
[2512] tldw_Server_API/app/core/config_sections/moderation.py
[2513] tldw_Server_API/app/core/config_sections/providers.py
[2514] tldw_Server_API/app/core/config_sections/rag.py
[2515] tldw_Server_API/app/core/config_sections/server.py
[2516] tldw_Server_API/app/core/config_sections/stt.py
[2517] tldw_Server_API/app/core/config_sections/types.py
```

### core/deprecations

```text
[2520] tldw_Server_API/app/core/deprecations/__init__.py
[2521] tldw_Server_API/app/core/deprecations/runtime_registry.py
```

### core/shared

```text
[2500] tldw_Server_API/app/core/__init__.py
[2501] tldw_Server_API/app/core/config.py
[2502] tldw_Server_API/app/core/config_paths.py
[2518] tldw_Server_API/app/core/config_utils.py
[2519] tldw_Server_API/app/core/custom_openai_providers.py
[2522] tldw_Server_API/app/core/exception_types.py
[2523] tldw_Server_API/app/core/exceptions.py
[2524] tldw_Server_API/app/core/feature_flags.py
[2525] tldw_Server_API/app/core/http_client.py
[2526] tldw_Server_API/app/core/security_utils.py
[2527] tldw_Server_API/app/core/startup_logging.py
[2528] tldw_Server_API/app/core/startup_preflight.py
[2529] tldw_Server_API/app/core/testing.py
```

### endpoints

```text
[0200] tldw_Server_API/app/api/v1/endpoints/__init__.py
[0617] tldw_Server_API/app/api/v2/endpoints/__init__.py
```

### runtime packaging and launch

```text
[0022] Helper_Scripts/docker_prepare_env.sh
[0023] apps/mcp-unified/pyproject.toml
[0109] pyproject.toml
[0110] start-sidecars.sh
[2811] tools/tldw-agent/go.mod
```

### schemas

```text
[0460] tldw_Server_API/app/api/v1/schemas/__init__.py
```

### server and worker launch

```text
[0001] Dockerfiles/ACP/Dockerfile
[0002] Dockerfiles/ACP/entrypoint.sh
[0003] Dockerfiles/Dockerfile.Ubuntu
[0004] Dockerfiles/Dockerfile.audio_gpu_worker
[0005] Dockerfiles/Dockerfile.prod
[0006] Dockerfiles/Dockerfile.worker
[0007] Dockerfiles/docker-compose.dev.yml
[0008] Dockerfiles/docker-compose.embeddings.yml
[0009] Dockerfiles/docker-compose.host-storage.yml
[0010] Dockerfiles/docker-compose.multi-user-postgres.yml
[0011] Dockerfiles/docker-compose.override.yml
[0012] Dockerfiles/docker-compose.pg.yml
[0013] Dockerfiles/docker-compose.postgres.yml
[0014] Dockerfiles/docker-compose.proxy-nginx.yml
[0015] Dockerfiles/docker-compose.proxy.yml
[0016] Dockerfiles/docker-compose.single-user.yml
[0017] Dockerfiles/docker-compose.workers.yml
[0018] Dockerfiles/docker-compose.yml
[0019] Dockerfiles/entrypoints/tldw-app-first-run.sh
```

### server entry point

```text
[0165] tldw_Server_API/app/__init__.py
[2530] tldw_Server_API/app/main.py
```

### server package and CLI

```text
[0164] tldw_Server_API/__init__.py
[2760] tldw_Server_API/cli/__init__.py
[2761] tldw_Server_API/cli/commands/__init__.py
[2762] tldw_Server_API/cli/commands/config.py
[2763] tldw_Server_API/cli/commands/database.py
[2764] tldw_Server_API/cli/commands/evaluation.py
[2765] tldw_Server_API/cli/commands/export.py
[2766] tldw_Server_API/cli/commands/health.py
[2767] tldw_Server_API/cli/commands/testing.py
[2768] tldw_Server_API/cli/commands/users.py
[2769] tldw_Server_API/cli/commands/watchlists.py
[2770] tldw_Server_API/cli/commands/webhooks.py
[2771] tldw_Server_API/cli/evals_cli.py
[2772] tldw_Server_API/cli/utils/__init__.py
[2773] tldw_Server_API/cli/utils/async_runner.py
[2774] tldw_Server_API/cli/utils/config.py
[2775] tldw_Server_API/cli/utils/interactive.py
[2776] tldw_Server_API/cli/utils/output.py
[2777] tldw_Server_API/cli/wizard/__init__.py
[2778] tldw_Server_API/cli/wizard/cli.py
[2779] tldw_Server_API/cli/wizard/profile_verify.py
[2780] tldw_Server_API/cli/wizard/profiles.py
[2781] tldw_Server_API/cli/wizard/utils/__init__.py
[2782] tldw_Server_API/cli/wizard/utils/detect.py
[2783] tldw_Server_API/cli/wizard/utils/env.py
[2784] tldw_Server_API/cli/wizard/utils/files.py
[2785] tldw_Server_API/cli/wizard/utils/format.py
[2786] tldw_Server_API/cli/wizard/utils/git.py
[2787] tldw_Server_API/scripts/server_lifecycle.py
```

### services and workers

```text
[2531] tldw_Server_API/app/services/__init__.py
[2532] tldw_Server_API/app/services/_placeholder_guard.py
[2534] tldw_Server_API/app/services/admin_acp_sessions_service.py
[2535] tldw_Server_API/app/services/admin_api_keys_service.py
[2536] tldw_Server_API/app/services/admin_audit_service.py
[2537] tldw_Server_API/app/services/admin_backup_jobs_worker.py
[2538] tldw_Server_API/app/services/admin_backup_scheduler.py
[2539] tldw_Server_API/app/services/admin_backup_schedules_service.py
[2540] tldw_Server_API/app/services/admin_budgets_service.py
[2541] tldw_Server_API/app/services/admin_bundle_service.py
[2542] tldw_Server_API/app/services/admin_byok_service.py
[2543] tldw_Server_API/app/services/admin_byok_validation_jobs_worker.py
[2544] tldw_Server_API/app/services/admin_byok_validation_service.py
[2545] tldw_Server_API/app/services/admin_config_profiles_service.py
[2546] tldw_Server_API/app/services/admin_data_ops_service.py
[2547] tldw_Server_API/app/services/admin_data_subject_requests_service.py
[2548] tldw_Server_API/app/services/admin_e2e_support_service.py
[2549] tldw_Server_API/app/services/admin_guardrails_service.py
[2550] tldw_Server_API/app/services/admin_llm_providers_service.py
[2551] tldw_Server_API/app/services/admin_maintenance_rotation_jobs_worker.py
[2552] tldw_Server_API/app/services/admin_maintenance_rotation_service.py
[2553] tldw_Server_API/app/services/admin_monitoring_alerts_service.py
[2554] tldw_Server_API/app/services/admin_network_service.py
[2555] tldw_Server_API/app/services/admin_orgs_service.py
[2556] tldw_Server_API/app/services/admin_personalization_service.py
[2557] tldw_Server_API/app/services/admin_profiles_service.py
[2558] tldw_Server_API/app/services/admin_rate_limits_service.py
[2559] tldw_Server_API/app/services/admin_registration_service.py
[2560] tldw_Server_API/app/services/admin_roles_permissions_service.py
[2561] tldw_Server_API/app/services/admin_router_analytics_service.py
[2562] tldw_Server_API/app/services/admin_scope_service.py
[2563] tldw_Server_API/app/services/admin_service.py
[2564] tldw_Server_API/app/services/admin_sessions_mfa_service.py
[2565] tldw_Server_API/app/services/admin_settings_service.py
[2566] tldw_Server_API/app/services/admin_system_ops_service.py
[2567] tldw_Server_API/app/services/admin_system_service.py
[2568] tldw_Server_API/app/services/admin_tool_catalog_service.py
[2569] tldw_Server_API/app/services/admin_uptime_history_service.py
[2570] tldw_Server_API/app/services/admin_usage_service.py
[2571] tldw_Server_API/app/services/admin_users_service.py
[2572] tldw_Server_API/app/services/admin_webhooks_service.py
[2573] tldw_Server_API/app/services/app_lifecycle.py
[2588] tldw_Server_API/app/services/enhanced_web_scraping_service.py
[2589] tldw_Server_API/app/services/ephemeral_store.py
[2603] tldw_Server_API/app/services/lifecycle_exceptions.py
[2604] tldw_Server_API/app/services/lifecycle_worker_catalog.py
[2605] tldw_Server_API/app/services/lifecycle_worker_engine.py
[2606] tldw_Server_API/app/services/lifecycle_worker_session.py
[2607] tldw_Server_API/app/services/lifecycle_worker_specs.py
[2608] tldw_Server_API/app/services/lifecycle_worker_startup_adapters.py
[2609] tldw_Server_API/app/services/lifecycle_workers.py
[2610] tldw_Server_API/app/services/lifespan_shutdown_sequence.py
[2611] tldw_Server_API/app/services/lifespan_startup_sequence.py
[2612] tldw_Server_API/app/services/lifespan_worker_runtime_state.py
[2615] tldw_Server_API/app/services/loop_lag_watchdog.py
[2649] tldw_Server_API/app/services/registration_service.py
[2654] tldw_Server_API/app/services/shutdown_audio_jobs_worker.py
[2655] tldw_Server_API/app/services/shutdown_auth_db_pool.py
[2656] tldw_Server_API/app/services/shutdown_cleanup_timed_segments.py
[2657] tldw_Server_API/app/services/shutdown_coordinated_legacy_components.py
[2658] tldw_Server_API/app/services/shutdown_coordinated_runtime.py
[2659] tldw_Server_API/app/services/shutdown_coordinator.py
[2660] tldw_Server_API/app/services/shutdown_core_jobs_worker.py
[2661] tldw_Server_API/app/services/shutdown_cpu_pools.py
[2662] tldw_Server_API/app/services/shutdown_data_tables_jobs_worker.py
[2663] tldw_Server_API/app/services/shutdown_evaluations_resources.py
[2664] tldw_Server_API/app/services/shutdown_executor_resources.py
[2665] tldw_Server_API/app/services/shutdown_files_jobs_worker.py
[2666] tldw_Server_API/app/services/shutdown_final_cleanup_tail.py
[2667] tldw_Server_API/app/services/shutdown_job_poller_handoff.py
[2668] tldw_Server_API/app/services/shutdown_jobs_metrics_reconcile.py
[2669] tldw_Server_API/app/services/shutdown_legacy_adapters.py
[2670] tldw_Server_API/app/services/shutdown_media_ingest_jobs_workers.py
[2671] tldw_Server_API/app/services/shutdown_models.py
[2672] tldw_Server_API/app/services/shutdown_notifications_compactor_websub_workers.py
[2673] tldw_Server_API/app/services/shutdown_optional_workers.py
[2674] tldw_Server_API/app/services/shutdown_owned_job_pollers.py
[2675] tldw_Server_API/app/services/shutdown_personalization_consolidation.py
[2676] tldw_Server_API/app/services/shutdown_post_runtime_cleanup.py
[2677] tldw_Server_API/app/services/shutdown_post_worker_services.py
[2678] tldw_Server_API/app/services/shutdown_pre_worker_cleanup.py
[2679] tldw_Server_API/app/services/shutdown_presentation_render_jobs_worker.py
[2680] tldw_Server_API/app/services/shutdown_privilege_snapshot_worker.py
[2681] tldw_Server_API/app/services/shutdown_prompt_studio_jobs_worker.py
[2682] tldw_Server_API/app/services/shutdown_reading_study_companion_jobs_workers.py
[2683] tldw_Server_API/app/services/shutdown_recipe_abtest_jobs_workers.py
[2684] tldw_Server_API/app/services/shutdown_reminder_admin_jobs_workers.py
[2685] tldw_Server_API/app/services/shutdown_resource_cleanup.py
[2686] tldw_Server_API/app/services/shutdown_runtime_monitors.py
[2687] tldw_Server_API/app/services/shutdown_telemetry_services.py
[2688] tldw_Server_API/app/services/shutdown_transition_handoff.py
[2689] tldw_Server_API/app/services/shutdown_transport_registry.py
[2690] tldw_Server_API/app/services/shutdown_unified_audit_services.py
[2691] tldw_Server_API/app/services/startup_acp_validation.py
[2692] tldw_Server_API/app/services/startup_auth.py
[2693] tldw_Server_API/app/services/startup_auth_runtime.py
[2694] tldw_Server_API/app/services/startup_auxiliary_services.py
[2695] tldw_Server_API/app/services/startup_bg_tasks.py
[2696] tldw_Server_API/app/services/startup_catalog_loading.py
[2697] tldw_Server_API/app/services/startup_chacha_warmup.py
[2698] tldw_Server_API/app/services/startup_claims_prompt_validation.py
[2699] tldw_Server_API/app/services/startup_claims_rebuild.py
[2700] tldw_Server_API/app/services/startup_cleanup_workers.py
[2701] tldw_Server_API/app/services/startup_compactor_websub_workers.py
[2702] tldw_Server_API/app/services/startup_content_backend_validation.py
[2703] tldw_Server_API/app/services/startup_content_jobs_pollers.py
[2704] tldw_Server_API/app/services/startup_core_initialization.py
[2705] tldw_Server_API/app/services/startup_environment_reporting.py
[2706] tldw_Server_API/app/services/startup_evaluations_warmup.py
[2707] tldw_Server_API/app/services/startup_heavy_init.py
[2708] tldw_Server_API/app/services/startup_heavy_policy.py
[2709] tldw_Server_API/app/services/startup_infra_services.py
[2710] tldw_Server_API/app/services/startup_maintenance_schedulers.py
[2711] tldw_Server_API/app/services/startup_mcp_validation.py
[2712] tldw_Server_API/app/services/startup_notifications_abtest_workers.py
[2713] tldw_Server_API/app/services/startup_optional_workers.py
[2714] tldw_Server_API/app/services/startup_owned_job_pollers.py
[2715] tldw_Server_API/app/services/startup_pg_rls.py
[2716] tldw_Server_API/app/services/startup_pre_core.py
[2717] tldw_Server_API/app/services/startup_preflight_reporting.py
[2718] tldw_Server_API/app/services/startup_primary_jobs_pollers.py
[2719] tldw_Server_API/app/services/startup_privilege_validation.py
[2720] tldw_Server_API/app/services/startup_prompts_close_worker.py
[2721] tldw_Server_API/app/services/startup_recurring_schedulers.py
[2722] tldw_Server_API/app/services/startup_resource_governor.py
[2723] tldw_Server_API/app/services/startup_runtime_monitors.py
[2724] tldw_Server_API/app/services/startup_sentry.py
[2725] tldw_Server_API/app/services/startup_service_groups.py
[2726] tldw_Server_API/app/services/startup_service_tail.py
[2727] tldw_Server_API/app/services/startup_sidecar_owned_jobs_pollers.py
[2728] tldw_Server_API/app/services/startup_study_privilege_jobs_pollers.py
[2729] tldw_Server_API/app/services/startup_tail_finalization.py
[2730] tldw_Server_API/app/services/startup_telemetry.py
[2731] tldw_Server_API/app/services/startup_test_runtime_guard.py
[2732] tldw_Server_API/app/services/startup_transition_gate.py
[2733] tldw_Server_API/app/services/startup_validation.py
[2734] tldw_Server_API/app/services/startup_warning_models.py
[2735] tldw_Server_API/app/services/startup_warning_registry.py
[2736] tldw_Server_API/app/services/startup_warning_sandbox.py
[2737] tldw_Server_API/app/services/startup_worker_bootstrap.py
[2738] tldw_Server_API/app/services/startup_worker_groups.py
[2747] tldw_Server_API/app/services/usage_aggregator.py
[2750] tldw_Server_API/app/services/worker_registry.py
[2751] tldw_Server_API/app/services/worker_startup_policy.py
```

### v1/API_Deps

```text
[0167] tldw_Server_API/app/api/v1/API_Deps/Audit_DB_Deps.py
[0178] tldw_Server_API/app/api/v1/API_Deps/backpressure.py
[0183] tldw_Server_API/app/api/v1/API_Deps/form_coercion.py
[0195] tldw_Server_API/app/api/v1/API_Deps/setup_deps.py
[0197] tldw_Server_API/app/api/v1/API_Deps/v1_endpoint_deps.py
[0198] tldw_Server_API/app/api/v1/API_Deps/validations_deps.py
```

### v1/endpoints

```text
[0201] tldw_Server_API/app/api/v1/endpoints/_in_memory_limits.py
[0202] tldw_Server_API/app/api/v1/endpoints/_pagination_utils.py
[0207] tldw_Server_API/app/api/v1/endpoints/admin/__init__.py
[0208] tldw_Server_API/app/api/v1/endpoints/admin/admin_acp_agents.py
[0209] tldw_Server_API/app/api/v1/endpoints/admin/admin_api_keys.py
[0210] tldw_Server_API/app/api/v1/endpoints/admin/admin_budgets.py
[0211] tldw_Server_API/app/api/v1/endpoints/admin/admin_bundle_ops.py
[0212] tldw_Server_API/app/api/v1/endpoints/admin/admin_byok.py
[0213] tldw_Server_API/app/api/v1/endpoints/admin/admin_circuit_breakers.py
[0214] tldw_Server_API/app/api/v1/endpoints/admin/admin_data_ops.py
[0215] tldw_Server_API/app/api/v1/endpoints/admin/admin_events_stream.py
[0216] tldw_Server_API/app/api/v1/endpoints/admin/admin_identity_providers.py
[0217] tldw_Server_API/app/api/v1/endpoints/admin/admin_impersonation.py
[0218] tldw_Server_API/app/api/v1/endpoints/admin/admin_llm_providers.py
[0219] tldw_Server_API/app/api/v1/endpoints/admin/admin_monitoring.py
[0220] tldw_Server_API/app/api/v1/endpoints/admin/admin_network.py
[0221] tldw_Server_API/app/api/v1/endpoints/admin/admin_ops.py
[0222] tldw_Server_API/app/api/v1/endpoints/admin/admin_orgs.py
[0223] tldw_Server_API/app/api/v1/endpoints/admin/admin_personalization.py
[0224] tldw_Server_API/app/api/v1/endpoints/admin/admin_profiles.py
[0225] tldw_Server_API/app/api/v1/endpoints/admin/admin_rate_limits.py
[0226] tldw_Server_API/app/api/v1/endpoints/admin/admin_rbac.py
[0227] tldw_Server_API/app/api/v1/endpoints/admin/admin_registration.py
[0228] tldw_Server_API/app/api/v1/endpoints/admin/admin_router_analytics.py
[0229] tldw_Server_API/app/api/v1/endpoints/admin/admin_sessions_mfa.py
[0230] tldw_Server_API/app/api/v1/endpoints/admin/admin_settings.py
[0231] tldw_Server_API/app/api/v1/endpoints/admin/admin_storage_quotas.py
[0232] tldw_Server_API/app/api/v1/endpoints/admin/admin_system.py
[0233] tldw_Server_API/app/api/v1/endpoints/admin/admin_tenant_provisioning.py
[0234] tldw_Server_API/app/api/v1/endpoints/admin/admin_tools.py
[0235] tldw_Server_API/app/api/v1/endpoints/admin/admin_usage.py
[0236] tldw_Server_API/app/api/v1/endpoints/admin/admin_user.py
[0237] tldw_Server_API/app/api/v1/endpoints/admin/admin_webhooks.py
[0238] tldw_Server_API/app/api/v1/endpoints/admin/startup_warnings.py
[0255] tldw_Server_API/app/api/v1/endpoints/audit.py
[0277] tldw_Server_API/app/api/v1/endpoints/config_admin.py
[0278] tldw_Server_API/app/api/v1/endpoints/config_info.py
[0299] tldw_Server_API/app/api/v1/endpoints/feedback.py
[0303] tldw_Server_API/app/api/v1/endpoints/health.py
[0359] tldw_Server_API/app/api/v1/endpoints/metrics.py
[0361] tldw_Server_API/app/api/v1/endpoints/moderation.py
[0362] tldw_Server_API/app/api/v1/endpoints/monitoring.py
[0385] tldw_Server_API/app/api/v1/endpoints/prototype_workspaces.py
[0396] tldw_Server_API/app/api/v1/endpoints/resource_governor.py
[0402] tldw_Server_API/app/api/v1/endpoints/self_monitoring.py
[0403] tldw_Server_API/app/api/v1/endpoints/setup.py
[0423] tldw_Server_API/app/api/v1/endpoints/test_support/__init__.py
[0424] tldw_Server_API/app/api/v1/endpoints/test_support/admin_e2e.py
[0427] tldw_Server_API/app/api/v1/endpoints/translate.py
```

### v1/schemas

```text
[0461] tldw_Server_API/app/api/v1/schemas/_compat.py
[0462] tldw_Server_API/app/api/v1/schemas/admin_rbac_schemas.py
[0463] tldw_Server_API/app/api/v1/schemas/admin_schemas.py
[0465] tldw_Server_API/app/api/v1/schemas/anthropic_messages.py
[0466] tldw_Server_API/app/api/v1/schemas/api_key_schemas.py
[0475] tldw_Server_API/app/api/v1/schemas/bundle_schemas.py
[0495] tldw_Server_API/app/api/v1/schemas/config_schemas.py
[0512] tldw_Server_API/app/api/v1/schemas/feedback_schemas.py
[0516] tldw_Server_API/app/api/v1/schemas/identity_provider_schemas.py
[0531] tldw_Server_API/app/api/v1/schemas/moderation_schemas.py
[0532] tldw_Server_API/app/api/v1/schemas/monitoring_schemas.py
[0539] tldw_Server_API/app/api/v1/schemas/openai_eval_schemas.py
[0543] tldw_Server_API/app/api/v1/schemas/pagination.py
[0555] tldw_Server_API/app/api/v1/schemas/prototype_workspace_schemas.py
[0567] tldw_Server_API/app/api/v1/schemas/response_envelope.py
[0571] tldw_Server_API/app/api/v1/schemas/setup_schemas.py
[0580] tldw_Server_API/app/api/v1/schemas/synthetic_eval_schemas.py
[0582] tldw_Server_API/app/api/v1/schemas/test_support_schemas.py
[0585] tldw_Server_API/app/api/v1/schemas/translate_schemas.py
[0597] tldw_Server_API/app/api/v1/schemas/webhook_schemas.py
[0601] tldw_Server_API/app/api/v1/schemas/world_book_schemas.py
```


## Research, retrieval and embeddings (290)

### core/Claims_Extraction

```text
[0923] tldw_Server_API/app/core/Claims_Extraction/__init__.py
[0924] tldw_Server_API/app/core/Claims_Extraction/adjudicator.py
[0925] tldw_Server_API/app/core/Claims_Extraction/alignment.py
[0926] tldw_Server_API/app/core/Claims_Extraction/analyze_types.py
[0927] tldw_Server_API/app/core/Claims_Extraction/anti_context_retriever.py
[0928] tldw_Server_API/app/core/Claims_Extraction/budget_guard.py
[0929] tldw_Server_API/app/core/Claims_Extraction/claims_clustering.py
[0930] tldw_Server_API/app/core/Claims_Extraction/claims_embeddings.py
[0931] tldw_Server_API/app/core/Claims_Extraction/claims_engine.py
[0932] tldw_Server_API/app/core/Claims_Extraction/claims_notifications.py
[0933] tldw_Server_API/app/core/Claims_Extraction/claims_rebuild_service.py
[0934] tldw_Server_API/app/core/Claims_Extraction/claims_service.py
[0935] tldw_Server_API/app/core/Claims_Extraction/claims_utils.py
[0936] tldw_Server_API/app/core/Claims_Extraction/extractor_catalog.py
[0937] tldw_Server_API/app/core/Claims_Extraction/extractor_registry.py
[0938] tldw_Server_API/app/core/Claims_Extraction/falsification.py
[0939] tldw_Server_API/app/core/Claims_Extraction/fva_pipeline.py
[0940] tldw_Server_API/app/core/Claims_Extraction/ingestion_claims.py
[0941] tldw_Server_API/app/core/Claims_Extraction/monitoring.py
[0942] tldw_Server_API/app/core/Claims_Extraction/output_parser.py
[0943] tldw_Server_API/app/core/Claims_Extraction/prompt_validation.py
[0944] tldw_Server_API/app/core/Claims_Extraction/review_assignment.py
[0945] tldw_Server_API/app/core/Claims_Extraction/runtime_config.py
[0946] tldw_Server_API/app/core/Claims_Extraction/span_alignment.py
[0947] tldw_Server_API/app/core/Claims_Extraction/verification_report.py
```

### core/Embeddings

```text
[1215] tldw_Server_API/app/core/Embeddings/ChromaDB_Library.py
[1216] tldw_Server_API/app/core/Embeddings/Embeddings_Server/Embeddings_Create.py
[1217] tldw_Server_API/app/core/Embeddings/Embeddings_Server/__init__.py
[1218] tldw_Server_API/app/core/Embeddings/__init__.py
[1219] tldw_Server_API/app/core/Embeddings/async_embeddings.py
[1220] tldw_Server_API/app/core/Embeddings/audit_adapter.py
[1221] tldw_Server_API/app/core/Embeddings/chunk_metadata_backfill.py
[1222] tldw_Server_API/app/core/Embeddings/connection_pool.py
[1223] tldw_Server_API/app/core/Embeddings/dlq_crypto.py
[1224] tldw_Server_API/app/core/Embeddings/embeddings_config.yaml
[1225] tldw_Server_API/app/core/Embeddings/error_recovery.py
[1226] tldw_Server_API/app/core/Embeddings/health_checks.py
[1227] tldw_Server_API/app/core/Embeddings/hyde.py
[1228] tldw_Server_API/app/core/Embeddings/jobs_adapter.py
[1229] tldw_Server_API/app/core/Embeddings/messages.py
[1230] tldw_Server_API/app/core/Embeddings/metrics_integration.py
[1231] tldw_Server_API/app/core/Embeddings/model_warmup.py
[1232] tldw_Server_API/app/core/Embeddings/multi_tier_cache.py
[1233] tldw_Server_API/app/core/Embeddings/rate_limiter.py
[1234] tldw_Server_API/app/core/Embeddings/redis_pipeline.py
[1235] tldw_Server_API/app/core/Embeddings/request_batching.py
[1236] tldw_Server_API/app/core/Embeddings/request_signing.py
[1237] tldw_Server_API/app/core/Embeddings/services/jobs_worker.py
[1238] tldw_Server_API/app/core/Embeddings/services/redis_worker.py
[1239] tldw_Server_API/app/core/Embeddings/services/vector_compactor.py
[1240] tldw_Server_API/app/core/Embeddings/sharding.py
[1241] tldw_Server_API/app/core/Embeddings/simplified_config.py
[1242] tldw_Server_API/app/core/Embeddings/vector_store_batches_db.py
[1243] tldw_Server_API/app/core/Embeddings/vector_store_meta_db.py
[1244] tldw_Server_API/app/core/Embeddings/worker_config.py
[1245] tldw_Server_API/app/core/Embeddings/workers/__init__.py
[1246] tldw_Server_API/app/core/Embeddings/workers/base_worker.py
[1247] tldw_Server_API/app/core/Embeddings/workers/storage_worker.py
```

### core/External_Sources

```text
[1323] tldw_Server_API/app/core/External_Sources/__init__.py
[1324] tldw_Server_API/app/core/External_Sources/connector_base.py
[1325] tldw_Server_API/app/core/External_Sources/connectors_service.py
[1326] tldw_Server_API/app/core/External_Sources/gmail.py
[1327] tldw_Server_API/app/core/External_Sources/google_drive.py
[1328] tldw_Server_API/app/core/External_Sources/notion.py
[1329] tldw_Server_API/app/core/External_Sources/onedrive.py
[1330] tldw_Server_API/app/core/External_Sources/policy.py
[1331] tldw_Server_API/app/core/External_Sources/reference_manager_adapter.py
[1332] tldw_Server_API/app/core/External_Sources/reference_manager_dedupe.py
[1333] tldw_Server_API/app/core/External_Sources/reference_manager_import.py
[1334] tldw_Server_API/app/core/External_Sources/reference_manager_types.py
[1335] tldw_Server_API/app/core/External_Sources/sync_adapter.py
[1336] tldw_Server_API/app/core/External_Sources/sync_coordinator.py
[1337] tldw_Server_API/app/core/External_Sources/zotero.py
```

### core/RAG

```text
[1832] tldw_Server_API/app/core/RAG/__init__.py
[1833] tldw_Server_API/app/core/RAG/block_to_chunks.py
[1834] tldw_Server_API/app/core/RAG/chunk_metadata.py
[1835] tldw_Server_API/app/core/RAG/exceptions.py
[1836] tldw_Server_API/app/core/RAG/personalization_scorer.py
[1837] tldw_Server_API/app/core/RAG/rag_custom_metrics.py
[1838] tldw_Server_API/app/core/RAG/rag_service/__init__.py
[1839] tldw_Server_API/app/core/RAG/rag_service/advanced_cache.py
[1840] tldw_Server_API/app/core/RAG/rag_service/advanced_config.py
[1841] tldw_Server_API/app/core/RAG/rag_service/advanced_reranking.py
[1842] tldw_Server_API/app/core/RAG/rag_service/advanced_retrieval.py
[1843] tldw_Server_API/app/core/RAG/rag_service/agentic_chunker.py
[1844] tldw_Server_API/app/core/RAG/rag_service/agentic_execution.py
[1845] tldw_Server_API/app/core/RAG/rag_service/agentic_tools.py
[1846] tldw_Server_API/app/core/RAG/rag_service/analytics_db.py
[1847] tldw_Server_API/app/core/RAG/rag_service/analytics_system.py
[1848] tldw_Server_API/app/core/RAG/rag_service/batch_processing.py
[1849] tldw_Server_API/app/core/RAG/rag_service/batch_utils.py
[1850] tldw_Server_API/app/core/RAG/rag_service/cache_invalidation.py
[1851] tldw_Server_API/app/core/RAG/rag_service/checkpoint.py
[1852] tldw_Server_API/app/core/RAG/rag_service/chromadb_optimizer.py
[1853] tldw_Server_API/app/core/RAG/rag_service/citations.py
[1854] tldw_Server_API/app/core/RAG/rag_service/claims.py
[1855] tldw_Server_API/app/core/RAG/rag_service/clarification_gate.py
[1856] tldw_Server_API/app/core/RAG/rag_service/config.py
[1857] tldw_Server_API/app/core/RAG/rag_service/connection_pool.py
[1858] tldw_Server_API/app/core/RAG/rag_service/database_retrievers.py
[1859] tldw_Server_API/app/core/RAG/rag_service/document_grader.py
[1860] tldw_Server_API/app/core/RAG/rag_service/document_processing_integration.py
[1861] tldw_Server_API/app/core/RAG/rag_service/embedding_cache.py
[1862] tldw_Server_API/app/core/RAG/rag_service/enhanced_chunking_integration.py
[1863] tldw_Server_API/app/core/RAG/rag_service/evidence_accumulator.py
[1864] tldw_Server_API/app/core/RAG/rag_service/evidence_chains.py
[1865] tldw_Server_API/app/core/RAG/rag_service/evidence_models.py
[1866] tldw_Server_API/app/core/RAG/rag_service/faithfulness.py
[1867] tldw_Server_API/app/core/RAG/rag_service/feedback_system.py
[1868] tldw_Server_API/app/core/RAG/rag_service/generation.py
[1869] tldw_Server_API/app/core/RAG/rag_service/generation_executor.py
[1870] tldw_Server_API/app/core/RAG/rag_service/granularity_router.py
[1871] tldw_Server_API/app/core/RAG/rag_service/guardrails.py
[1872] tldw_Server_API/app/core/RAG/rag_service/health_check.py
[1873] tldw_Server_API/app/core/RAG/rag_service/hyde.py
[1874] tldw_Server_API/app/core/RAG/rag_service/knowledge_strips.py
[1875] tldw_Server_API/app/core/RAG/rag_service/media_search.py
[1876] tldw_Server_API/app/core/RAG/rag_service/metrics_collector.py
[1877] tldw_Server_API/app/core/RAG/rag_service/observability.py
[1878] tldw_Server_API/app/core/RAG/rag_service/parent_retrieval.py
[1879] tldw_Server_API/app/core/RAG/rag_service/payload_exemplars.py
[1880] tldw_Server_API/app/core/RAG/rag_service/performance_monitor.py
[1881] tldw_Server_API/app/core/RAG/rag_service/post_generation_verifier.py
[1882] tldw_Server_API/app/core/RAG/rag_service/post_retrieval_coordinator.py
[1883] tldw_Server_API/app/core/RAG/rag_service/precomputed_spans.py
[1884] tldw_Server_API/app/core/RAG/rag_service/prf.py
[1885] tldw_Server_API/app/core/RAG/rag_service/profiles.py
[1886] tldw_Server_API/app/core/RAG/rag_service/prompt_templates.py
[1887] tldw_Server_API/app/core/RAG/rag_service/quality_gating.py
[1888] tldw_Server_API/app/core/RAG/rag_service/quality_graders.py
[1889] tldw_Server_API/app/core/RAG/rag_service/query_classifier.py
[1890] tldw_Server_API/app/core/RAG/rag_service/query_expansion.py
[1891] tldw_Server_API/app/core/RAG/rag_service/query_features.py
[1892] tldw_Server_API/app/core/RAG/rag_service/quick_wins.py
[1893] tldw_Server_API/app/core/RAG/rag_service/rag_protocols.py
[1894] tldw_Server_API/app/core/RAG/rag_service/regression.py
[1895] tldw_Server_API/app/core/RAG/rag_service/request_bundle.py
[1896] tldw_Server_API/app/core/RAG/rag_service/request_resolution.py
[1897] tldw_Server_API/app/core/RAG/rag_service/research_agent.py
[1898] tldw_Server_API/app/core/RAG/rag_service/resilience.py
[1899] tldw_Server_API/app/core/RAG/rag_service/response_mapping.py
[1900] tldw_Server_API/app/core/RAG/rag_service/response_writer.py
[1901] tldw_Server_API/app/core/RAG/rag_service/result_model.py
[1902] tldw_Server_API/app/core/RAG/rag_service/retrieval_executor.py
[1903] tldw_Server_API/app/core/RAG/rag_service/retrieval_metrics.py
[1904] tldw_Server_API/app/core/RAG/rag_service/retrieval_plan.py
[1905] tldw_Server_API/app/core/RAG/rag_service/rewrite_cache.py
[1906] tldw_Server_API/app/core/RAG/rag_service/security_filters.py
[1907] tldw_Server_API/app/core/RAG/rag_service/semantic_cache.py
[1908] tldw_Server_API/app/core/RAG/rag_service/source_health.py
[1909] tldw_Server_API/app/core/RAG/rag_service/streaming_executor.py
[1910] tldw_Server_API/app/core/RAG/rag_service/suggestion_generator.py
[1911] tldw_Server_API/app/core/RAG/rag_service/synonyms_registry.py
[1912] tldw_Server_API/app/core/RAG/rag_service/table_serialization.py
[1913] tldw_Server_API/app/core/RAG/rag_service/trust_contracts.py
[1914] tldw_Server_API/app/core/RAG/rag_service/types.py
[1915] tldw_Server_API/app/core/RAG/rag_service/unified_pipeline.py
[1916] tldw_Server_API/app/core/RAG/rag_service/user_personalization_store.py
[1917] tldw_Server_API/app/core/RAG/rag_service/utils.py
[1918] tldw_Server_API/app/core/RAG/rag_service/vector_stores/__init__.py
[1919] tldw_Server_API/app/core/RAG/rag_service/vector_stores/base.py
[1920] tldw_Server_API/app/core/RAG/rag_service/vector_stores/chromadb_adapter.py
[1921] tldw_Server_API/app/core/RAG/rag_service/vector_stores/factory.py
[1922] tldw_Server_API/app/core/RAG/rag_service/vector_stores/pgvector_adapter.py
[1923] tldw_Server_API/app/core/RAG/rag_service/web_fallback.py
```

### core/Research

```text
[1928] tldw_Server_API/app/core/Research/__init__.py
[1929] tldw_Server_API/app/core/Research/artifact_store.py
[1930] tldw_Server_API/app/core/Research/broker.py
[1931] tldw_Server_API/app/core/Research/chat_handoff.py
[1932] tldw_Server_API/app/core/Research/checkpoint_service.py
[1933] tldw_Server_API/app/core/Research/discovery/__init__.py
[1934] tldw_Server_API/app/core/Research/discovery/adapters.py
[1935] tldw_Server_API/app/core/Research/discovery/catalog.py
[1936] tldw_Server_API/app/core/Research/discovery/identity.py
[1937] tldw_Server_API/app/core/Research/discovery/models.py
[1938] tldw_Server_API/app/core/Research/discovery/oa.py
[1939] tldw_Server_API/app/core/Research/discovery/router.py
[1940] tldw_Server_API/app/core/Research/discovery/service.py
[1941] tldw_Server_API/app/core/Research/exporter.py
[1942] tldw_Server_API/app/core/Research/jobs.py
[1943] tldw_Server_API/app/core/Research/jobs_worker.py
[1944] tldw_Server_API/app/core/Research/limits.py
[1945] tldw_Server_API/app/core/Research/models.py
[1946] tldw_Server_API/app/core/Research/planner.py
[1947] tldw_Server_API/app/core/Research/providers/__init__.py
[1948] tldw_Server_API/app/core/Research/providers/academic.py
[1949] tldw_Server_API/app/core/Research/providers/config.py
[1950] tldw_Server_API/app/core/Research/providers/local.py
[1951] tldw_Server_API/app/core/Research/providers/synthesis.py
[1952] tldw_Server_API/app/core/Research/providers/web.py
[1953] tldw_Server_API/app/core/Research/service.py
[1954] tldw_Server_API/app/core/Research/streaming.py
[1955] tldw_Server_API/app/core/Research/synthesizer.py
```

### core/Research_Workspace

```text
[1956] tldw_Server_API/app/core/Research_Workspace/__init__.py
[1957] tldw_Server_API/app/core/Research_Workspace/capabilities.py
```

### core/Search_and_Research

```text
[2046] tldw_Server_API/app/core/Search_and_Research/__Init__.py
```

### core/Text2SQL

```text
[2219] tldw_Server_API/app/core/Text2SQL/__init__.py
[2220] tldw_Server_API/app/core/Text2SQL/connectors.py
[2221] tldw_Server_API/app/core/Text2SQL/executor.py
[2222] tldw_Server_API/app/core/Text2SQL/service.py
[2223] tldw_Server_API/app/core/Text2SQL/source_registry.py
[2224] tldw_Server_API/app/core/Text2SQL/sql_guard.py
```

### core/Third_Party

```text
[2225] tldw_Server_API/app/core/Third_Party/Arxiv.py
[2226] tldw_Server_API/app/core/Third_Party/BioRxiv.py
[2227] tldw_Server_API/app/core/Third_Party/ChemRxiv.py
[2228] tldw_Server_API/app/core/Third_Party/Crossref.py
[2229] tldw_Server_API/app/core/Third_Party/EarthRxiv.py
[2230] tldw_Server_API/app/core/Third_Party/Elsevier_Scopus.py
[2231] tldw_Server_API/app/core/Third_Party/Figshare.py
[2232] tldw_Server_API/app/core/Third_Party/HAL.py
[2233] tldw_Server_API/app/core/Third_Party/IACR.py
[2234] tldw_Server_API/app/core/Third_Party/IEEE_Xplore.py
[2235] tldw_Server_API/app/core/Third_Party/OSF.py
[2236] tldw_Server_API/app/core/Third_Party/OpenAlex.py
[2237] tldw_Server_API/app/core/Third_Party/PMC_OA.py
[2238] tldw_Server_API/app/core/Third_Party/PMC_OAI.py
[2239] tldw_Server_API/app/core/Third_Party/PubMed.py
[2240] tldw_Server_API/app/core/Third_Party/RePEc.py
[2241] tldw_Server_API/app/core/Third_Party/Semantic_Scholar.py
[2242] tldw_Server_API/app/core/Third_Party/Springer_Nature.py
[2243] tldw_Server_API/app/core/Third_Party/Unpaywall.py
[2244] tldw_Server_API/app/core/Third_Party/Vixra.py
[2245] tldw_Server_API/app/core/Third_Party/Zenodo.py
[2246] tldw_Server_API/app/core/Third_Party/__init__.py
```

### core/WebClipper

```text
[2356] tldw_Server_API/app/core/WebClipper/__init__.py
[2357] tldw_Server_API/app/core/WebClipper/service.py
```

### core/WebSearch

```text
[2358] tldw_Server_API/app/core/WebSearch/Web_Search.py
[2359] tldw_Server_API/app/core/WebSearch/__init__.py
```

### core/Web_Scraping

```text
[2360] tldw_Server_API/app/core/Web_Scraping/Article_Extractor_Lib.py
[2361] tldw_Server_API/app/core/Web_Scraping/WebSearch_APIs.py
[2362] tldw_Server_API/app/core/Web_Scraping/__init__.py
[2363] tldw_Server_API/app/core/Web_Scraping/cookie_scraping/cookie_cloner.py
[2364] tldw_Server_API/app/core/Web_Scraping/enhanced_web_scraping.py
[2365] tldw_Server_API/app/core/Web_Scraping/filters.py
[2366] tldw_Server_API/app/core/Web_Scraping/handlers.py
[2367] tldw_Server_API/app/core/Web_Scraping/outbound_policy.py
[2368] tldw_Server_API/app/core/Web_Scraping/scoring.py
[2369] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/__init__.py
[2370] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/analyzers/__init__.py
[2371] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/analyzers/behavioral_detector.py
[2372] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/analyzers/captcha_detector.py
[2373] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/analyzers/fingerprint_analyzer.py
[2374] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/analyzers/integrity_analyzer.py
[2375] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/analyzers/js_detector.py
[2376] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/analyzers/rate_limit_profiler.py
[2377] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/analyzers/robots_checker.py
[2378] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/analyzers/tls_analyzer.py
[2379] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/analyzers/waf_detector.py
[2380] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/policy_context.py
[2381] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/recommendations/__init__.py
[2382] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/recommendations/recommender.py
[2383] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/runner.py
[2384] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/scoring/__init__.py
[2385] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/scoring/scoring_engine.py
[2386] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/utils/__init__.py
[2387] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/utils/browser_identities.py
[2388] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/utils/impersonate_target.py
[2389] tldw_Server_API/app/core/Web_Scraping/scraper_analyzers/utils/waf_result_parser.py
[2390] tldw_Server_API/app/core/Web_Scraping/scraper_router.py
[2391] tldw_Server_API/app/core/Web_Scraping/ua_profiles.py
[2392] tldw_Server_API/app/core/Web_Scraping/url_utils.py
```

### services and workers

```text
[2580] tldw_Server_API/app/services/claims_alerts_scheduler.py
[2581] tldw_Server_API/app/services/claims_review_metrics_scheduler.py
[2749] tldw_Server_API/app/services/web_scraping_service.py
```

### v1/endpoints

```text
[0273] tldw_Server_API/app/api/v1/endpoints/claims.py
[0286] tldw_Server_API/app/api/v1/endpoints/embeddings_v5_production_enhanced.py
[0372] tldw_Server_API/app/api/v1/endpoints/paper_search.py
[0387] tldw_Server_API/app/api/v1/endpoints/rag_health.py
[0388] tldw_Server_API/app/api/v1/endpoints/rag_unified.py
[0392] tldw_Server_API/app/api/v1/endpoints/research.py
[0393] tldw_Server_API/app/api/v1/endpoints/research_discovery.py
[0394] tldw_Server_API/app/api/v1/endpoints/research_runs.py
[0395] tldw_Server_API/app/api/v1/endpoints/research_workspace.py
[0425] tldw_Server_API/app/api/v1/endpoints/text2sql.py
[0430] tldw_Server_API/app/api/v1/endpoints/vector_stores_openai.py
[0440] tldw_Server_API/app/api/v1/endpoints/web_clipper.py
[0441] tldw_Server_API/app/api/v1/endpoints/web_scraping.py
```

### v1/schemas

```text
[0491] tldw_Server_API/app/api/v1/schemas/claims_schemas.py
[0506] tldw_Server_API/app/api/v1/schemas/embeddings_abtest_schemas.py
[0507] tldw_Server_API/app/api/v1/schemas/embeddings_models.py
[0544] tldw_Server_API/app/api/v1/schemas/paper_search_schemas.py
[0557] tldw_Server_API/app/api/v1/schemas/rag_schemas_simple.py
[0558] tldw_Server_API/app/api/v1/schemas/rag_schemas_unified.py
[0563] tldw_Server_API/app/api/v1/schemas/research_discovery_schemas.py
[0564] tldw_Server_API/app/api/v1/schemas/research_runs_schemas.py
[0565] tldw_Server_API/app/api/v1/schemas/research_schemas.py
[0566] tldw_Server_API/app/api/v1/schemas/research_workspace_capabilities.py
[0583] tldw_Server_API/app/api/v1/schemas/text2sql_schemas.py
[0596] tldw_Server_API/app/api/v1/schemas/web_clipper_schemas.py
[0598] tldw_Server_API/app/api/v1/schemas/websearch_schemas.py
```


## Visual novels (64)

### core/VN_Assets

```text
[2280] tldw_Server_API/app/core/VN_Assets/__init__.py
[2281] tldw_Server_API/app/core/VN_Assets/cleanup_blockers.py
[2282] tldw_Server_API/app/core/VN_Assets/concurrency.py
[2283] tldw_Server_API/app/core/VN_Assets/constants.py
[2284] tldw_Server_API/app/core/VN_Assets/jobs.py
[2285] tldw_Server_API/app/core/VN_Assets/manifest.py
[2286] tldw_Server_API/app/core/VN_Assets/matrix.py
[2287] tldw_Server_API/app/core/VN_Assets/models.py
[2288] tldw_Server_API/app/core/VN_Assets/portability/__init__.py
[2289] tldw_Server_API/app/core/VN_Assets/portability/archive.py
[2290] tldw_Server_API/app/core/VN_Assets/portability/conflicts.py
[2291] tldw_Server_API/app/core/VN_Assets/portability/constants.py
[2292] tldw_Server_API/app/core/VN_Assets/portability/exporter.py
[2293] tldw_Server_API/app/core/VN_Assets/portability/fingerprints.py
[2294] tldw_Server_API/app/core/VN_Assets/portability/importer.py
[2295] tldw_Server_API/app/core/VN_Assets/portability/models.py
[2296] tldw_Server_API/app/core/VN_Assets/portability/preview.py
[2297] tldw_Server_API/app/core/VN_Assets/prompts.py
[2298] tldw_Server_API/app/core/VN_Assets/service.py
[2299] tldw_Server_API/app/core/VN_Assets/state.py
[2300] tldw_Server_API/app/core/VN_Assets/storage.py
[2301] tldw_Server_API/app/core/VN_Assets/worker.py
```

### core/VN_Platform

```text
[2302] tldw_Server_API/app/core/VN_Platform/__init__.py
[2303] tldw_Server_API/app/core/VN_Platform/capabilities.py
[2304] tldw_Server_API/app/core/VN_Platform/errors.py
[2305] tldw_Server_API/app/core/VN_Platform/idempotency.py
```

### core/VN_Play

```text
[2306] tldw_Server_API/app/core/VN_Play/__init__.py
[2307] tldw_Server_API/app/core/VN_Play/adapters.py
[2308] tldw_Server_API/app/core/VN_Play/assets.py
[2309] tldw_Server_API/app/core/VN_Play/branch_navigation.py
[2310] tldw_Server_API/app/core/VN_Play/constants.py
[2311] tldw_Server_API/app/core/VN_Play/errors.py
[2312] tldw_Server_API/app/core/VN_Play/gates.py
[2313] tldw_Server_API/app/core/VN_Play/generated_outputs.py
[2314] tldw_Server_API/app/core/VN_Play/models.py
[2315] tldw_Server_API/app/core/VN_Play/parser.py
[2316] tldw_Server_API/app/core/VN_Play/script_runtime.py
[2317] tldw_Server_API/app/core/VN_Play/service.py
[2318] tldw_Server_API/app/core/VN_Play/setup_options.py
[2319] tldw_Server_API/app/core/VN_Play/state.py
```

### core/VN_Policy

```text
[2320] tldw_Server_API/app/core/VN_Policy/__init__.py
[2321] tldw_Server_API/app/core/VN_Policy/service.py
```

### core/VN_Scripts

```text
[2322] tldw_Server_API/app/core/VN_Scripts/__init__.py
[2323] tldw_Server_API/app/core/VN_Scripts/authoring_catalog.py
[2324] tldw_Server_API/app/core/VN_Scripts/authoring_errors.py
[2325] tldw_Server_API/app/core/VN_Scripts/authoring_graph.py
[2326] tldw_Server_API/app/core/VN_Scripts/models.py
[2327] tldw_Server_API/app/core/VN_Scripts/playtest.py
[2328] tldw_Server_API/app/core/VN_Scripts/service.py
[2329] tldw_Server_API/app/core/VN_Scripts/snippet_patcher.py
[2330] tldw_Server_API/app/core/VN_Scripts/templates.py
[2331] tldw_Server_API/app/core/VN_Scripts/validator.py
```

### services and workers

```text
[2748] tldw_Server_API/app/services/vn_asset_jobs_worker.py
```

### v1/endpoints

```text
[0432] tldw_Server_API/app/api/v1/endpoints/vn_assets.py
[0433] tldw_Server_API/app/api/v1/endpoints/vn_capabilities.py
[0434] tldw_Server_API/app/api/v1/endpoints/vn_play.py
[0435] tldw_Server_API/app/api/v1/endpoints/vn_policy.py
[0436] tldw_Server_API/app/api/v1/endpoints/vn_scripts.py
```

### v1/schemas

```text
[0588] tldw_Server_API/app/api/v1/schemas/vn_asset_schemas.py
[0589] tldw_Server_API/app/api/v1/schemas/vn_capabilities_schemas.py
[0590] tldw_Server_API/app/api/v1/schemas/vn_common_schemas.py
[0591] tldw_Server_API/app/api/v1/schemas/vn_play_schemas.py
[0592] tldw_Server_API/app/api/v1/schemas/vn_policy_schemas.py
[0593] tldw_Server_API/app/api/v1/schemas/vn_script_schemas.py
```
