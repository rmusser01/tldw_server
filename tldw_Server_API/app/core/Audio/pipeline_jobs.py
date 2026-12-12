"""Audio conversion stages shared by cancellation and worker selection."""

AUDIO_PIPELINE_JOB_TYPES = (
    "audio_download",
    "audio_convert",
    "audio_transcribe",
    "audio_chunk",
    "audio_analyze",
    "audio_store",
)
