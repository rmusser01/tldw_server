"""Federated subject ownership on the caller's AuthNZ write connection."""

# An existing link may refresh its claims, but only for the same local user.
# A conflicting owner returns no row, without modifying any part of the link.
# Neither can a sign-in reactivate a link that is no longer active.
BIND_OR_REFRESH_IDENTITY = """
    INSERT INTO federated_identities (
        identity_provider_id, external_subject, user_id, external_username,
        external_email, last_claims_hash, last_seen_at, status
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT (identity_provider_id, external_subject) DO UPDATE SET
        external_username = excluded.external_username,
        external_email = excluded.external_email,
        last_claims_hash = excluded.last_claims_hash,
        last_seen_at = excluded.last_seen_at,
        status = excluded.status,
        updated_at = CURRENT_TIMESTAMP
    WHERE federated_identities.user_id = excluded.user_id
      AND (federated_identities.status = 'active' OR federated_identities.status = excluded.status)
    RETURNING id, identity_provider_id, external_subject, user_id, external_username,
              external_email, last_claims_hash, last_seen_at, status, created_at, updated_at
"""
