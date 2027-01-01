"""Fixed, backend-specific DDL for the evaluation ledger rolling-upgrade guard."""

# A draining evaluations worker writes its local source before separately
# inserting legacy entries. Once a day has a snapshot, only the source is authoritative.
PG_EVAL_GUARD_READY = """
    SELECT EXISTS (
        SELECT 1 FROM pg_catalog.pg_trigger
        WHERE tgrelid = 'public.resource_daily_ledger'::regclass
          AND tgname = 'evaluation_snapshot_guard' AND tgenabled IN ('O', 'A')
          AND NOT tgisinternal AND tgtype = 7  -- BEFORE INSERT, FOR EACH ROW
          AND tgfoid = to_regprocedure('public.guard_legacy_evaluation_entry()')
    )
"""
PG_EVAL_GUARD_FUNCTION = """
    CREATE OR REPLACE FUNCTION public.guard_legacy_evaluation_entry() RETURNS trigger
    LANGUAGE plpgsql SET search_path = pg_catalog AS $$
    BEGIN
        PERFORM pg_advisory_xact_lock(NEW.day_utc - DATE '1970-01-01', hashtext('evaluation:' || NEW.entity_value));
        IF EXISTS (
            SELECT 1 FROM public.resource_daily_ledger
            WHERE day_utc = NEW.day_utc AND entity_scope = 'user' AND entity_value = NEW.entity_value
              AND category = NEW.category AND starts_with(op_id, 'evals-total:')
        ) THEN
            RETURN NULL;
        END IF;
        RETURN NEW;
    END;
    $$
"""
PG_EVAL_GUARD_TRIGGER = """
    CREATE TRIGGER evaluation_snapshot_guard BEFORE INSERT ON public.resource_daily_ledger
    FOR EACH ROW WHEN (
        NEW.entity_scope = 'user' AND NEW.category IN ('evaluations', 'tokens') AND (
            starts_with(NEW.op_id, 'evals:' || NEW.entity_value || ':') OR
            NEW.op_id IN ('evals-legacy:' || NEW.entity_value || ':' || to_char(NEW.day_utc, 'YYYY-MM-DD'),
                         'evals-legacy-tokens:' || NEW.entity_value || ':' || to_char(NEW.day_utc, 'YYYY-MM-DD'))
        )
    ) EXECUTE FUNCTION public.guard_legacy_evaluation_entry()
"""
SQLITE_EVAL_GUARD = """
    CREATE TRIGGER IF NOT EXISTS main.evaluation_snapshot_guard BEFORE INSERT ON resource_daily_ledger
    WHEN NEW.entity_scope = 'user' AND NEW.category IN ('evaluations', 'tokens') AND (
        substr(NEW.op_id, 1, length('evals:' || NEW.entity_value || ':')) = 'evals:' || NEW.entity_value || ':'
        OR NEW.op_id IN ('evals-legacy:' || NEW.entity_value || ':' || NEW.day_utc,
                        'evals-legacy-tokens:' || NEW.entity_value || ':' || NEW.day_utc)
    ) AND EXISTS (
        SELECT 1 FROM resource_daily_ledger
        WHERE day_utc = NEW.day_utc AND entity_scope = 'user' AND entity_value = NEW.entity_value
          AND category = NEW.category AND op_id >= 'evals-total:' AND op_id < 'evals-total;'
    )
    BEGIN SELECT RAISE(IGNORE); END
"""
