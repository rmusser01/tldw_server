export default {
  "monitors": {
    "items": [{
      "id": "m1",
      "watchlist_id": 12,
      "job_id": 55,
      "revision": 3,
      "generation": "g1",
      "status": "active",
      "spec": {
        "watchlist_id": 12,
        "query": {"text": "maize", "providers": ["openalex"], "orcid": "0000-0002-1825-0097"},
        "schedule": {"timezone": "America/Denver", "local_time": "07:30"},
        "limits": {"initial_days": 7, "works_per_run": 200, "cards_per_day": 20},
        "delivery": {"max_items": 10, "email": false, "chatbook": false, "audio": false},
        "analysis_enabled": true,
        "analysis_target": {"provider": "local", "model": "test-model"},
        "confirmed_ids": ["A123"]
      },
      "health": {
        "overdue": {"slot": "2026-12-20", "since": "2026-12-20T15:30:00Z"},
        "last_success": "2026-12-18T14:30:00Z",
        "last_check": {
          "status": "partial", "run_id": 99, "revision": 3, "new_count": 0,
          "complete_empty": false, "providers": {"openalex": {"status": "rate_limited", "count": 0, "new_count": 0}}
        }
      },
      "next_run_at": "2026-12-20T14:30:00Z"
    }],
    "pagination": {"mode": "offset", "limit": 100, "offset": 0, "total": null, "next_offset": null, "has_more": false},
    "settings": {"provider": "local", "model": "test-model", "cards_per_day": 30}
  },
  "preview": {
    "query": {"text": "maize", "providers": ["openalex"], "orcid": "0000-0002-1825-0097"},
    "next_run_at": "2026-12-21T14:30:00Z",
    "providers": {
      "openalex": {
        "status": "more", "truncated": true, "identities": {"A123": "Researcher"}, "identity_token": "proof",
        "results": [{"title": "Irrigation timing", "abstract": null, "aliases": {"openalex": "W123"}}]
      }
    }
  }
}
