# CLI Reference

This guide covers command-line tools and commands for working with tldw_server.

## Architecture Note

As of v0.1.0+, tldw_server uses a **FastAPI-first architecture**. The primary interface is the REST API, accessible at `http://127.0.0.1:8000/docs` when the server is running. The legacy Gradio UI and `summarize.py` CLI have been deprecated.

**Primary interfaces:**
- **REST API**: Full-featured API with OpenAPI documentation at `/docs`
- **Next.js WebUI**: Modern web interface at `apps/tldw-frontend/`

## Starting the Server

Canonical startup and first-run setup steps are maintained in the self-hosting profile guides.

- Start here: [Self-Hosting Profiles](../../Getting_Started/README.md)
- Local single-user setup: [Profile_Local_Single_User.md](../../Getting_Started/Profile_Local_Single_User.md)
- Docker single-user setup: [Profile_Docker_Single_User.md](../../Getting_Started/Profile_Docker_Single_User.md)
- Docker multi-user + Postgres setup: [Profile_Docker_Multi_User_Postgres.md](../../Getting_Started/Profile_Docker_Multi_User_Postgres.md)

After completing one profile guide, use:

- API Documentation: `http://127.0.0.1:8000/docs`
- Quickstart Guide: `http://127.0.0.1:8000/api/v1/config/quickstart`

## Evaluation commands

`tldw-evals eval` runs G-Eval, RAG, response-quality and custom metric judges. Direct commands and JSON batch records accept a provider and model. RAG and quality save scored results in the selected evaluation history by default. Use the global `--db-path` to select that SQLite file. G-Eval keeps its existing `geval_results.json` report in the current directory. Each of these three commands accepts `--no-save`. Custom metrics return a score without writing history.

```bash
tldw-evals --db-path ./Databases/evaluations.db eval quality "What color is the sky?" "Blue." --provider ollama --model local-judge
tldw-evals eval batch evaluations.json --output results.json
```

Quality always evaluates relevance, completeness, clarity and accuracy. Repeat `--criteria` to add named criteria. In a batch record, `save` accepts a JSON boolean. A failed or unscored record includes its one-based index and an error. The command finishes the other records, writes the requested report, and exits with a failure status if any record failed or was unscored.

### Evaluation health and provider checks

```bash
tldw-evals --db-path ./Databases/evaluations.db health check --format json
tldw-evals test providers --provider openai
tldw-evals test providers --all
```

`health check` inspects the selected evaluation tables before opening rate limiting and webhook registration storage. It checks audit storage separately and never sends a test webhook. A readable registration store with no registrations or a disabled component reports `not_configured`. If the database is unavailable, dependent checks report `not_tested`. Exit code 1 means a required check failed or timed out. A metrics-only failure produces `degraded` and exits 0, as does a healthy report.

`test providers` uses the deployment’s configured model, credentials and provider overrides for a minimal validation call. Providers may charge for the request. The default is OpenAI. The `--all` set covers OpenAI, Anthropic, Google, Cohere and Groq. Unconfigured entries are identified separately. Exit code 0 requires at least one successful probe and no failed or timed-out providers. An unconfigured single provider exits 1.

Set `monitoring.health_checks.timeout_seconds` in the evaluations YAML to change the per-check timeout. The default is 5 seconds and the maximum is 30 seconds. Only positive finite values are accepted.

## Running Tests

```bash
# Run all tests
python -m pytest -v

# Run with coverage report
python -m pytest --cov=tldw_Server_API --cov-report=term-missing

# Run specific test categories
python -m pytest -m "unit" -v        # Unit tests only
python -m pytest -m "integration" -v # Integration tests only

# Run tests for a specific module
python -m pytest tldw_Server_API/tests/TTS/ -v
python -m pytest tldw_Server_API/tests/AuthNZ/ -v
```

## Helper Scripts

Several helper scripts are available in `Helper_Scripts/`:

### Documentation

```bash
# Refresh published documentation (copies to Docs/Published/)
bash Helper_Scripts/refresh_docs_published.sh
```

### TTS Installers

```bash
# Install TTS backends with their dependencies and models
python Helper_Scripts/TTS_Installers/install_tts_kokoro.py
python Helper_Scripts/TTS_Installers/install_tts_chatterbox.py
python Helper_Scripts/TTS_Installers/install_tts_vibevoice.py --variant 1.5B
python Helper_Scripts/TTS_Installers/install_tts_neutts.py --prefetch

# Download Kokoro assets separately
python Helper_Scripts/download_kokoro_assets.py \
  --repo-id onnx-community/Kokoro-82M-v1.0-ONNX-timestamped \
  --model-path models/kokoro/onnx/model.onnx \
  --voices-dir models/kokoro/voices
```

### AuthNZ Initialization

```bash
# Initialize authentication database
python -m tldw_Server_API.app.core.AuthNZ.initialize
```

## Environment Variables

Key environment variables for CLI usage:

| Variable | Purpose |
|----------|---------|
| `AUTH_MODE` | `single_user` or `multi_user` |
| `SINGLE_USER_API_KEY` | API key for single-user mode |
| `DATABASE_URL` | AuthNZ database URL |
| `OPENAI_API_KEY` | OpenAI API key |
| `ANTHROPIC_API_KEY` | Anthropic API key |

See `Docs/Published/Env_Vars.md` for the complete list.

## API Examples with curl

Once the server is running, you can interact with it using curl:

```bash
# Set your API key
export API_KEY="your-api-key-here"

# Check server health
curl -s http://127.0.0.1:8000/health

# List LLM providers
curl -s http://127.0.0.1:8000/api/v1/llm/providers \
  -H "X-API-KEY: $API_KEY" | jq

# Add media for ingestion
curl -X POST http://127.0.0.1:8000/api/v1/media/add \
  -H "X-API-KEY: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=VIDEO_ID"}'

# Chat completion (OpenAI-compatible)
curl -X POST http://127.0.0.1:8000/api/v1/chat/completions \
  -H "X-API-KEY: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# Text-to-speech
curl -X POST http://127.0.0.1:8000/api/v1/audio/speech \
  -H "X-API-KEY: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"kokoro","voice":"af_bella","input":"Hello from tldw_server"}' \
  --output speech.mp3
```

## Git Commands

Standard git operations for development:

```bash
# Check repository status
git status

# View recent commits
git log --oneline -10

# Create a feature branch
git checkout -b feature/my-feature

# Stage and commit changes
git add specific_file.py
git commit -m "Description of changes"
```

## Debugging

### Log Levels

The server uses Loguru for logging. Control verbosity through the config or environment:

```bash
# Set log level via environment
export LOG_LEVEL=DEBUG
# Start the server using your selected profile guide command sequence
```

### Common Issues

| Issue | Solution |
| ----- | -------- |
| Port already in use | Change port: `--port 8001` |
| Database locked | Ensure single connection or use proper context managers |
| Missing API key | Check `.env` file or `Config_Files/config.txt` |
| FFmpeg not found | Install: `brew install ffmpeg` or `apt install ffmpeg` |

## See Also

- [Self-Hosting Profiles](../../Getting_Started/README.md)
- [Authentication Setup](../Server/Authentication_Setup.md)
- [API Documentation](../../API-related/API_README.md)
- [TTS Getting Started](../WebUI_Extension/TTS_Getting_Started.md)
