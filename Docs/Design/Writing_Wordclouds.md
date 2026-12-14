# Writing Wordclouds (Design)

## Goal
Expose a writing-module feature to generate word clouds from arbitrary user-supplied text. Output is JSON only, computed in the background and cached.

## API
### Create/Queue
`POST /api/v1/writing/wordclouds`

Request:
```json
{
  "text": "string",
  "options": {
    "max_words": 100,
    "min_word_length": 3,
    "keep_numbers": false,
    "stopwords": ["optional", "list"]
  }
}
```

Response (202 when queued, 200 when cached/ready):
```json
{
  "id": "hash-id",
  "status": "queued|running|ready|failed",
  "cached": true,
  "result": {
    "words": [{"text":"example","weight":12}],
    "meta": {"input_chars":123, "total_tokens":456, "top_n":100}
  },
  "error": null
}
```

### Fetch Status/Result
`GET /api/v1/writing/wordclouds/{id}`

## Storage
ChaChaNotes stores wordclouds in `writing_wordclouds`.
- `id` (TEXT primary key, scoped per owner on shared PostgreSQL)
- `status` (queued|running|ready|failed)
- `options_json`, `words_json`, `meta_json`, `error`
- `input_chars` (INTEGER)
- timestamps + `client_id`

The public ID remains the SHA-256 hash of trimmed text, a newline and the sorted JSON options including the algorithm version. Each owner retains access to existing IDs. The cache does not store the original input text.

## Background Flow

A POST for new input claims a queued row and schedules one background task. Duplicate submissions receive HTTP 202 while the attempt is queued or running. A ready result returns HTTP 200 with `cached` set to true. GET reports the current state, including a terminal failure.

After a failure, submit the same text and options to retry. If a process stops while a task is queued or running, resubmit after five minutes without a state change. Only the request that renews the claim schedules recovery. Polling does not supply the text needed to recompute the result.

The worker verifies its claim before computing and before publishing success or failure. Tests may run the same worker inline. See [ADR-324](../ADR/324-writing-wordcloud-claims.md) for the ownership and retry rules.

## Tokenization/Weights
- Normalize to lowercase.
- Regex tokens over `[\w'-]+`, filter by length.
- Optional stopword removal (default English list).
- Weight = raw frequency.
