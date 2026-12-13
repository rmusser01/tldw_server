# Watchlist feed validation

When a user adds an RSS source, the server must verify that the URL serves a document the Watchlists reader can consume. The document structure determines the format. Feed URLs can lack a file extension, publishers sometimes send a generic content type, and a new feed can have zero entries.

Single adds, bulk adds, OPML imports and edits that change an RSS URL or switch a source to RSS perform this check before saving. Collections subscriptions use the same sources table and check. Website sources and edits to feed metadata require no network request. Existing YouTube normalization runs before validation.

The validator reads a bounded response through the server's outbound network policy, including redirects. The reader and validator recognize RSS channels, Atom 1.0 feeds and RSS 1.0 channels in RDF documents. HTML, unrelated XML and malformed documents prompt the user to supply a direct feed URL or select Website. An unreachable feed can be retried. A batch reports results per entry in submission order.

URL and type edits check that the stored pair still matches what the request validated. If someone edits the address during verification, the API returns HTTP 409 so they can retry with the current source. The setup wizard retains the watchlist ID after a rejected source, allowing the user to correct it in place.

[ADR-026](../ADR/026-security-outbound-egress-and-ssrf-policy.md) governs outbound URL checks. Feed validation uses the existing tenant egress policy and streaming HTTP client for each hop.

The setup wizard tracks newly created sources separately from memberships added for reused sources. When retrying setup with a shorter list, it detaches reused sources that the wizard added and preserves their records and other watchlist memberships. Memberships already present before setup remain in place.
