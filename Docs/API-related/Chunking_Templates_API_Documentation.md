# Chunking Templates API Documentation

## Overview

The Chunking Templates API provides a powerful way to define, manage, and apply reusable document chunking configurations. Templates allow you to standardize how different types of content are processed, ensuring consistency across your application.

## Key Features

- **Template Management**: Create, read, update, and delete chunking templates
- **Built-in Templates**: Pre-configured templates for common document types
- **Template Application**: Apply templates to text content via API
- **Template Validation**: Validate template configurations before saving
- **Seed-Based Learning**: Learn hierarchical boundary rules from a seed document (`/learn`)
- **Auto-Match**: Rank templates by filename/title/url/media type (`/match`)
- **Integration**: Use templates with the existing chunking API

## Base URL

```
http://localhost:8000/api/v1/chunking/templates
```

## Auth + Rate Limits

Authentication is required and follows the server’s AuthNZ mode:
- Single-user mode: include `X-API-KEY: <your_key>` header
- Multi-user mode: include `Authorization: Bearer <JWT>` header
The same requirements apply to all endpoints documented below. Standard limits apply; template operations are lightweight and subject to standard RPM.

## Endpoints

### 1. List Templates

**GET** `/api/v1/chunking/templates`

List all available chunking templates with optional filtering.

#### Query Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| include_builtin | boolean | true | Include built-in templates |
| include_custom | boolean | true | Include custom templates |
| tags | array[string] | null | Filter by tags |
| user_id | string | null | Filter by user ID |

#### Response

```json
{
  "templates": [
    {
      "id": 1,
      "uuid": "550e8400-e29b-41d4-a716-446655440000",
      "name": "academic_paper",
      "description": "Template for processing academic papers",
      "template_json": "{...}",
      "is_builtin": true,
      "tags": ["academic", "research", "paper"],
      "created_at": "2024-01-24T10:00:00Z",
      "updated_at": "2024-01-24T10:00:00Z",
      "version": 1,
      "user_id": null
    }
  ],
  "total": 1
}
```

#### Example Request

```bash
curl -X GET "http://localhost:8000/api/v1/chunking/templates?tags=academic&include_custom=false"
```

### 2. Get Template

**GET** `/api/v1/chunking/templates/{template_name}`

Retrieve a specific template by name.

#### Path Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| template_name | string | Yes | Name of the template |

#### Response

```json
{
  "id": 1,
  "uuid": "550e8400-e29b-41d4-a716-446655440000",
  "name": "academic_paper",
  "description": "Template for processing academic papers",
  "template_json": "{\"preprocessing\":[...],\"chunking\":{...},\"postprocessing\":[...]}",
  "is_builtin": true,
  "tags": ["academic", "research"],
  "created_at": "2024-01-24T10:00:00Z",
  "updated_at": "2024-01-24T10:00:00Z",
  "version": 1,
  "user_id": null
}
```

#### Example Request

```bash
curl -X GET "http://localhost:8000/api/v1/chunking/templates/academic_paper"
```

### 3. Create Template

**POST** `/api/v1/chunking/templates`

Create a new chunking template.

#### Request Body

```json
{
  "name": "custom_template",
  "description": "My custom chunking template",
  "tags": ["custom", "example"],
  "user_id": "user123",
  "template": {
    "preprocessing": [
      {
        "operation": "normalize_whitespace",
        "config": {
          "max_line_breaks": 2
        }
      }
    ],
    "chunking": {
      "method": "sentences",
      "config": {
        "max_size": 5,
        "overlap": 1
      }
    },
    "postprocessing": [
      {
        "operation": "filter_empty",
        "config": {
          "min_length": 20
        }
      }
    ]
  }
}
```

#### Response

Status: 201 Created

```json
{
  "id": 2,
  "uuid": "660e8400-e29b-41d4-a716-446655440001",
  "name": "custom_template",
  "description": "My custom chunking template",
  "template_json": "{...}",
  "is_builtin": false,
  "tags": ["custom", "example"],
  "created_at": "2024-01-24T11:00:00Z",
  "updated_at": "2024-01-24T11:00:00Z",
  "version": 1,
  "user_id": "user123"
}
```

#### Example (hierarchical boundaries)

Create a template that enables hierarchical splitting with custom chapter/appendix boundaries:

```bash
curl -X POST "http://localhost:8000/api/v1/chunking/templates" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "chapters_and_appendices",
    "description": "Chapters and appendices with headings",
    "tags": ["book", "chapters"],
    "template": {
      "chunking": {
        "method": "sentences",
        "config": {
          "max_size": 8,
          "overlap": 2,
          "hierarchical": true,
          "hierarchical_template": {
            "boundaries": [
              {"kind": "chapter",  "pattern": "^Chapter\\s+\\d+\\b",  "flags": "im"},
              {"kind": "appendix", "pattern": "^Appendix\\s+[A-Z]\\b", "flags": "im"}
            ]
          }
        }
      }
    }
  }'
```

Notes:
- Allowed flags: only `i` and `m`.
- Limits: max 20 rules; max pattern length 256 chars.

### 4. Update Template

**PUT** `/api/v1/chunking/templates/{template_name}`

Update an existing template (cannot update built-in templates).

#### Path Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| template_name | string | Yes | Name of the template |

#### Request Body

```json
{
  "description": "Updated description",
  "tags": ["updated", "modified"],
  "template": {
    "chunking": {
      "method": "sentences",
      "config": {
        "max_size": 10,
        "overlap": 2
      }
    }
  }
}
```

### 5. Delete Template

**DELETE** `/api/v1/chunking/templates/{template_name}`

Delete a template (cannot delete built-in templates).

#### Path Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| template_name | string | Yes | Name of the template |

#### Query Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| hard_delete | boolean | false | Permanently delete instead of soft delete |

### 6. Apply Template

**POST** `/api/v1/chunking/templates/apply`

Apply a template to process text content.

Query Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| include_metadata | boolean | false | If true, `chunks` items include `{text, metadata}` objects; otherwise returns a list of strings |

#### Request Body

```json
{
  "template_name": "academic_paper",
  "text": "Your text content to be chunked...",
  "override_options": {
    "max_size": 10
  }
}
```

#### Response

```json
{
  "template_name": "academic_paper",
  "chunks": [
    "First chunk of text...",
    "Second chunk of text...",
    "Third chunk of text..."
  ],
  "metadata": {
    "chunk_count": 3,
    "template_version": 1
  }
}
```

### 7. Validate Template

**POST** `/api/v1/chunking/templates/validate`

Validate a template configuration without saving it. A successful HTTP 200 response reports `valid`, field-specific `errors`, and nonfatal `warnings`. Create, update, and learn-with-save apply the same rules. An invalid configuration on those routes returns HTTP 422 before storage.

#### Request Body

```json
{
  "preprocessing": [...],
  "chunking": {
    "method": "words",
    "config": {
      "max_size": 100
    }
  },
  "postprocessing": [...]
}
```

#### Response

```json
{
  "valid": true,
  "errors": null,
  "warnings": null
}
```

### 8. Match Templates (Auto-select)

**POST** `/api/v1/chunking/templates/match`

Return templates ranked by a simple metadata-based score.

#### Query Parameters (sent via query string)

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| media_type | string | No | e.g., `document`, `ebook`, `web_document` |
| title | string | No | Document title to test regex matches |
| url | string | No | Source URL to test regex matches |
| filename | string | No | Filename to test regex matches |

#### Response

```json
{
  "matches": [
    { "name": "academic_paper", "score": 0.83, "priority": 2 },
    { "name": "code_documentation", "score": 0.5, "priority": 1 }
  ]
}
```

Notes:
- Matching and ingestion auto-apply sort by descending score, then descending integer `priority` (default 0). Exact ties retain catalog order. A nonempty top-level classifier supplies the entire rule, including its priority. If it is absent or empty, both paths use the classifier under `chunking.config`.
- Classifier block can be placed top-level or under `chunking.config`:
  ```json
  {
    "classifier": {
      "media_types": ["document"],
      "filename_regex": ".*\\.(md|pdf)$",
      "title_regex": "(guide|paper)",
      "min_score": 0.3,
      "priority": 1
    }
  }
  ```

### 9. Learn Template (from seed document)

**POST** `/api/v1/chunking/templates/learn`

Preview a hierarchical template generated from the example. Set `save` to true to store it. The saved rules contain no sample text.

The learner keeps only the heading styles it finds outside fenced code blocks. It checks numbered chapters, numbered sections, Abstract, References and Markdown ATX headings in that order. The first four checks ignore case. For example, `# Abstract` matches the ATX rule alone. A blank example or one without supported headings yields an empty list of custom rules. The hierarchical parser still applies its built-in defaults.

#### Request Body

```json
{
  "name": "my_seeded_template",
  "example_text": "# Abstract\nThis paper...\n# Introduction\n...",
  "description": "Learned from sample paper",
  "save": true,
  "classifier": { "media_types": ["document"], "title_regex": "(paper|study)" }
}
```

#### Response

```json
{
  "template": {
    "name": "my_seeded_template",
    "description": "Learned from sample paper",
    "chunking": {
      "method": "sentences",
      "config": {
        "hierarchical": true,
        "hierarchical_template": {
          "boundaries": [
            { "kind": "header_atx", "pattern": "^\\s*#{1,6}\\s+.+$", "flags": "m" }
          ]
        },
        "classifier": { "media_types": ["document"], "title_regex": "(paper|study)" }
      }
    }
  },
  "saved": true
}
```

Validation limits:
- Max 20 boundary rules; `pattern` ≤ 256 chars; `flags` ≤ 10 chars.
- Allowed regex flags are `i` and `m` only.
- Prefer anchored, case-insensitive rules for stability (e.g., `^\\s*Abstract\\b`, flags `im`).

## Built-in Templates

The system comes with several pre-configured templates:

### 1. academic_paper
- **Description**: Template for processing academic papers
- **Method**: Sentences
- **Features**: Section extraction, intelligent merging
- **Tags**: academic, research, paper, scientific

### 2. code_documentation
- **Description**: Template for processing code documentation
- **Method**: Structure-aware (`structure_aware`)
- **Features**: Preserves code blocks and headers
- **Tags**: code, documentation, technical, programming

## Diagnostics Headers

The templates endpoints emit optional diagnostic headers to help operators identify DB capability mismatches. List, get, create, apply, update, delete, match, and learn-with-save report which store served the request.

- `X-Template-DB-Class`: Fully-qualified class name of the DB dependency instance used by the endpoint.
- `X-Template-DB-Capability`: `native` if the DB provides native template methods; `fallback` if the endpoint is using an in-memory fallback store due to missing methods.
- `X-Template-DB-Missing`: Comma-separated list of missing DB methods (e.g., `create_chunking_template,get_chunking_template`).
- `X-Template-DB-Hint`: A short suggestion to ensure the correct DB capability is wired: `Use a native media DB session that implements chunking-template methods.`

Fallback stores custom templates per authenticated owner in the current server process. A template created there is available to list, match, apply, update and delete. Saving a learned template with an existing name returns HTTP 409. Updates increment the stored version. Restarting the process clears fallback records.

Adapters with partial database support can still read their native catalog. If an edit requires a missing method, its fallback result takes precedence for that owner while fallback is enabled. With `CHUNKING_TEMPLATES_FALLBACK_ENABLED=0`, operations requiring missing methods return HTTP 500 with `FALLBACK_DISABLED`. Learning with `save=false` requires no template storage.

Example (curl):

```
curl -s -D - http://localhost:8000/api/v1/chunking/templates | head
HTTP/1.1 200 OK
X-Template-DB-Class: tldw_Server_API.app.core.DB_Management.media_db.runtime.session.MediaDbSession
X-Template-DB-Capability: native
...
```

If you see `fallback` and missing methods, review the DI wiring at `tldw_Server_API/app/api/v1/API_Deps/DB_Deps.py` and ensure your override (in tests) or production container uses a native media DB session.

### 3. chat_conversation
- **Description**: Template for processing chat conversations
- **Method**: Sentences
- **Features**: Context preservation with overlap
- **Tags**: chat, conversation, dialogue, messaging

### 4. book_chapters
- **Description**: Template for processing books by chapters
- **Method**: Regex-based chapter detection
- **Features**: Chapter boundary detection, metadata addition
- **Tags**: book, ebook, chapters, novel, long-form

### 5. transcript_dialogue
- **Description**: Template for processing transcripts with speakers
- **Method**: Regex-based speaker detection
- **Features**: Speaker identification, dialogue preservation
- **Tags**: transcript, dialogue, interview, meeting, podcast

### 6. legal_document
- **Description**: Template for processing legal documents
- **Method**: Paragraph-based with section preservation
- **Features**: Section numbering preservation, formal structure
- **Tags**: legal, contract, law, document, formal

## Template Configuration Structure

### Complete Template Schema

```json
{
  "name": "template_name",
  "description": "Template description",
  "tags": ["tag1", "tag2"],
  "preprocessing": [
    {
      "operation": "operation_name",
      "config": {
        // Operation-specific configuration
      }
    }
  ],
  "chunking": {
    "method": "chunking_method",
    "config": {
      "max_size": 100,
      "overlap": 20,
      "hierarchical": true,
      "hierarchical_template": {
        "boundaries": [
          { "kind": "header_atx", "pattern": "^\\s*#{1,6}\\s+.+$", "flags": "m" }
        ]
      },
      // Method-specific options
    }
  },
  "postprocessing": [
    {
      "operation": "operation_name",
      "config": {
        // Operation-specific configuration
      }
    }
  ]
}
```

### Available Operations

#### Preprocessing Operations
- `normalize_whitespace`: Normalize spacing and line breaks
- `remove_headers`: Remove header sections
- `extract_sections`: Extract sections based on patterns
- `clean_markdown`: Clean markdown formatting
- `detect_language`: Auto-detect text language

#### Chunking Methods
- `words`: Chunk by word count
- `sentences`: Chunk by sentence count
- `paragraphs`: Chunk by paragraph count
- `tokens`: Chunk by token count
- `semantic`: Semantic similarity-based chunking
- `json`: Chunk JSON structures
- `xml`: Chunk XML structures
- `ebook_chapters`: Chapter/section-based chunking for long-form content
- `rolling_summarize`: LLM-assisted rolling summarization
- `structure_aware`: Markdown/code-aware structure-preserving chunking
- `propositions`: Extract and chunk by propositions/claims

#### Postprocessing Operations
- `add_overlap`: Add overlap between chunks
- `filter_empty`: Remove empty or short chunks
- `merge_small`: Merge small chunks
- `add_metadata`: Add metadata to chunks
- `format_chunks`: Format chunks with templates

## Compatibility Notes

- Classifier location: `classifier` may be top-level or under `chunking.config`. Both are supported for matching and validation.
- Hierarchical options: `hierarchical` and `hierarchical_template` must be provided under `chunking.config` (top-level keys are ignored by the validator).
- Preprocessing and postprocessing accept `{operation, config}` and the older `{type, params}` form. Both use the operations listed for their stage above. Unknown methods, unknown operations, and malformed options are rejected before saving. Previously saved templates using either form continue to apply.
- On `/apply`, set explicit chunking options in `override_options`. Values take precedence in this order, highest first — explicit request values, direct chunk-stage fields, legacy `params`, then `config`. Omitted values keep the template setting. Zero overlap and `hierarchical: false` are explicit overrides, even when the template defines hierarchy boundaries.
- `metadata.applied_options` reports the selected method, size, overlap, hierarchy mode and selected public method settings. The response omits arbitrary custom fields. Both response modes use the same processing path. The default returns text strings and `include_metadata=true` returns `{text, metadata}` objects.

### Interpreting template metadata

`filter_empty` retains the surviving records and their original hierarchy. For hierarchical chunks, a merge, added overlap, prefix or other text rewrite has no reliable single source span. Its metadata sets `offsets_valid` to false and both offsets to null. The ordered `source_chunks` list contains the original chunk metadata, including section paths and source ranges where available. A filter or merge can therefore leave gaps in the original indices.

Rolling summaries use `start_index` and `end_index` to identify the source sentences. Formatting a single summary preserves that mapping. Combining summaries or changing the source during preprocessing marks the offsets invalid.

Preprocessing fields such as `detected_language` accompany each result. If preprocessing changed the input, `offset_reference` is `preprocessed` and the chunk ranges refer to text entering the chunking stage. The first surviving record carries the document-wide `sections` list once. Later records refer to it via `sections_chunk_index: 0`. Section positions refer to the text at the extraction step.

## Integration with Existing Chunking API

Templates can be used with the existing chunking endpoint by specifying the `template_name` parameter:

```bash
curl -X POST "http://localhost:8000/api/v1/chunking/chunk_text" \
  -H "Content-Type: application/json" \
  -d '{
    "text_content": "Your text here...",
    "options": {
      "template_name": "academic_paper",
      "max_size": 10
    }
  }'
```

On `/chunk_text`, the explicitly supplied fields of `options` override the named template. The selected method governs provider setup, processing and the response. If an inherited overlap exceeds a requested smaller size, the overlap drops to one less than the size. Each result carries `template_applied`, `template_version` and zero-based output indices.

An absent or inaccessible name uses ordinary chunking on `/chunk_text` and returns 404 on `/apply`. Once a template is found, a processing error ends the request. The server never starts a second chunking pass. For `/chunk_text`, invalid saved LLM step settings return 422, other invalid saved configurations and rejected provider output return 400, missing credentials or an unavailable user database return 503, and unexpected storage failures return 500. An administrator policy denial returns 403.

## Error Handling

### Common Error Responses

#### 400 Bad Request
```json
{
  "detail": "Invalid template configuration: chunking method required"
}
```

#### 404 Not Found
```json
{
  "detail": "Template 'non_existent' not found"
}
```

#### 409 Conflict
```json
{
  "detail": "Template with name 'duplicate_name' already exists"
}
```

#### 500 Internal Server Error
```json
{
  "detail": "Internal server error: Database connection failed"
}
```

## Best Practices

1. **Template Naming**: Use descriptive, lowercase names with underscores
2. **Tags**: Use consistent tags for easy filtering
3. **Versioning**: Templates automatically version on updates
4. **Testing**: Always validate templates before production use
5. **Built-in Templates**: Use built-in templates as starting points
6. **Override Options**: Use override options for temporary adjustments

## Examples

### Example 1: Creating a Custom News Article Template

```bash
curl -X POST "http://localhost:8000/api/v1/chunking/templates" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "news_article",
    "description": "Template for news articles with headline preservation",
    "tags": ["news", "article", "journalism"],
    "template": {
      "preprocessing": [
        {
          "operation": "extract_sections",
          "config": {
            "pattern": "^(HEADLINE|BYLINE|DATELINE):"
          }
        }
      ],
      "chunking": {
        "method": "paragraphs",
        "config": {
          "max_size": 3,
          "overlap": 1
        }
      },
      "postprocessing": [
        {
          "operation": "filter_empty",
          "config": {
            "min_length": 50
          }
        },
        {
          "operation": "add_metadata",
          "config": {
            "prefix": "[Article Section {index}] "
          }
        }
      ]
    }
  }'
```

### Example 2: Processing a Research Paper

```python
import json
from urllib.request import Request, urlopen

def request_json(method, url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

# Apply the academic_paper template
result = request_json(
    "POST",
    "http://localhost:8000/api/v1/chunking/templates/apply",
    {
        "template_name": "academic_paper",
        "text": """
        # Abstract
        This paper presents a novel approach...

        # Introduction
        Recent advances in machine learning...

        # Methodology
        We propose a three-stage approach...
        """,
    },
)

chunks = result["chunks"]
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}: {chunk[:100]}...")
```

### Example 3: Batch Processing with Templates

```python
import json
from urllib.request import Request, urlopen

def request_json(method, url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

documents = [
    {"type": "academic_paper", "text": "..."},
    {"type": "code_documentation", "text": "..."},
    {"type": "legal_document", "text": "..."}
]

for doc in documents:
    result = request_json(
        "POST",
        "http://localhost:8000/api/v1/chunking/templates/apply",
        {
            "template_name": doc["type"],
            "text": doc["text"],
        },
    )
    print(f"Processed {doc['type']}: {result['metadata']['chunk_count']} chunks")
```

## Migration Guide

If you're currently using the chunking API without templates, here's how to migrate:

### Before (Direct Chunking)
```json
{
  "text_content": "Your text...",
  "options": {
    "method": "sentences",
    "max_size": 5,
    "overlap": 1
  }
}
```

### After (Using Templates)
```json
{
  "text_content": "Your text...",
  "options": {
    "template_name": "academic_paper"
  }
}
```

Or create a custom template matching your current configuration:
```bash
curl -X POST "/api/v1/chunking/templates" \
  -d '{
    "name": "my_config",
    "template": {
      "chunking": {
        "method": "sentences",
        "config": {
          "max_size": 5,
          "overlap": 1
        }
      }
    }
  }'
```

---
*Last Updated: October 2025*
*API Version: 1.0.0*
