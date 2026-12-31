"""Exact PostgreSQL credential DDL shared by migrations and the AuthNZ SQL guard."""

_SCOPE = "current_setting('app.provider_scope', true)"
_USER = f"{_SCOPE} = 'user:' || user_id::text"
_OAUTH = f"{_SCOPE} = 'oauth:' || user_id::text"
_SHARED = f"{_SCOPE} = 'shared:' || scope_type || ':' || scope_id::text"
_CALLBACK = f"{_SCOPE} = 'callback:' || provider || ':' || encode(sha256(convert_to(state, 'UTF8')), 'hex')"
_EXPIRED = f"{_SCOPE} = 'purge' AND (consumed_at IS NOT NULL OR expires_at < CURRENT_TIMESTAMP)"
PROVIDER_DDL = {
    "user_provider_secrets": (
        "ALTER TABLE user_provider_secrets ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE user_provider_secrets FORCE ROW LEVEL SECURITY",
        f"CREATE POLICY credential_scope ON user_provider_secrets USING ({_USER}) WITH CHECK ({_USER})",
    ),
    "org_provider_secrets": (
        "ALTER TABLE org_provider_secrets ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE org_provider_secrets FORCE ROW LEVEL SECURITY",
        f"CREATE POLICY credential_scope ON org_provider_secrets USING ({_SHARED}) WITH CHECK ({_SHARED})",
        "CREATE POLICY credential_inventory ON org_provider_secrets FOR SELECT "
        f"USING ({_SCOPE} = 'inventory' OR {_SCOPE} = 'inventory:' || scope_type)",
    ),
    "byok_oauth_state": (
        "ALTER TABLE byok_oauth_state ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE byok_oauth_state FORCE ROW LEVEL SECURITY",
        f"CREATE POLICY credential_scope ON byok_oauth_state USING (({_OAUTH}) OR ({_CALLBACK})) WITH CHECK (({_OAUTH}) OR ({_CALLBACK}))",
        f"CREATE POLICY expired_read ON byok_oauth_state FOR SELECT USING ({_EXPIRED})",
        f"CREATE POLICY expired_purge ON byok_oauth_state FOR DELETE USING ({_EXPIRED})",
    ),
    "llm_provider_overrides": (
        "ALTER TABLE llm_provider_overrides ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE llm_provider_overrides FORCE ROW LEVEL SECURITY",
        f"CREATE POLICY credential_scope ON llm_provider_overrides USING ({_SCOPE} = 'overrides') WITH CHECK ({_SCOPE} = 'overrides')",
    ),
    "byok_validation_runs": (
        "ALTER TABLE byok_validation_runs ENABLE ROW LEVEL SECURITY",
        "ALTER TABLE byok_validation_runs FORCE ROW LEVEL SECURITY",
        f"CREATE POLICY credential_scope ON byok_validation_runs USING ({_SCOPE} = 'validation') WITH CHECK ({_SCOPE} = 'validation')",
    ),
}
PROVIDER_STATEMENTS = frozenset(statement for statements in PROVIDER_DDL.values() for statement in statements)
