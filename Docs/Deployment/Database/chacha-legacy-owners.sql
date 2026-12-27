-- Offline PostgreSQL maintenance only. See chacha-legacy-owners.md.
-- Use one transaction. An empty, duplicate or stale manifest aborts the batch.
CREATE TEMP TABLE chacha_owner_map (
    kind text NOT NULL CHECK (kind IN ('notes', 'character_cards')),
    row_id text NOT NULL CHECK (btrim(row_id) <> ''),
    old_label text NOT NULL CHECK (old_label ~ '[A-Za-z]'),
    expected_version bigint NOT NULL CHECK (expected_version > 0),
    owner_id text NOT NULL CHECK (owner_id ~ '^[1-9][0-9]*$'),
    evidence_ref text NOT NULL CHECK (btrim(evidence_ref) <> ''),
    PRIMARY KEY (kind, row_id)
) ON COMMIT DROP;

-- Load reviewed mappings here.

DO $repair$
DECLARE
    changed_notes bigint;
    changed_cards bigint;
    reference record;
    linked boolean;
BEGIN
    IF row_security_active('public.notes') OR row_security_active('public.character_cards') THEN
        RAISE EXCEPTION 'Owner repair requires the offline maintenance role';
    END IF;

    LOCK TABLE public.notes, public.character_cards IN SHARE ROW EXCLUSIVE MODE;
    -- The graph trigger queues every inserted note. Invalidate only derived
    -- parser state bearing the exact old label, then requeue after repair.
    DELETE FROM public.note_graph_dirty AS d USING pg_temp.chacha_owner_map AS m
     WHERE m.kind = 'notes' AND d.note_id = m.row_id AND d.owner_user_id = m.old_label;
    DELETE FROM public.note_graph_note_state AS s USING pg_temp.chacha_owner_map AS m
     WHERE m.kind = 'notes' AND s.note_id = m.row_id AND s.owner_user_id = m.old_label;

    -- Even a composite FK can cascade an owner change into another record.
    -- Reject every incoming ID reference, including sync receipts and exemplars.
    FOR reference IN
        SELECT parent.relname AS kind, fk.conrelid::regclass AS child_table, child.attname AS child_column
          FROM pg_constraint fk
          JOIN pg_class parent ON parent.oid = fk.confrelid
          JOIN LATERAL unnest(fk.conkey, fk.confkey) AS keys(child_num, parent_num) ON true
          JOIN pg_attribute child ON child.attrelid = fk.conrelid AND child.attnum = keys.child_num
          JOIN pg_attribute target ON target.attrelid = fk.confrelid AND target.attnum = keys.parent_num
         WHERE fk.contype = 'f' AND target.attname = 'id'
           AND fk.confrelid IN ('public.notes'::regclass, 'public.character_cards'::regclass)
    LOOP
        IF row_security_active(reference.child_table) THEN
            RAISE EXCEPTION 'Owner repair requires full visibility of linked tables';
        END IF;
        EXECUTE format(
            'SELECT EXISTS (SELECT 1 FROM %s child JOIN pg_temp.chacha_owner_map m
                 ON child.%I::text = m.row_id WHERE m.kind = $1)',
            reference.child_table, reference.child_column
        ) INTO linked USING reference.kind;
        IF linked THEN
            RAISE EXCEPTION 'Review linked records separately (%).', reference.child_table;
        END IF;
    END LOOP;

    UPDATE public.notes AS n SET client_id = m.owner_id
      FROM pg_temp.chacha_owner_map AS m
     WHERE m.kind = 'notes' AND n.id = m.row_id
       AND n.client_id = m.old_label AND n.version = m.expected_version
       AND n.conversation_id IS NULL AND n.message_id IS NULL;
    GET DIAGNOSTICS changed_notes = ROW_COUNT;

    UPDATE public.character_cards AS c SET client_id = m.owner_id
      FROM pg_temp.chacha_owner_map AS m
     WHERE m.kind = 'character_cards' AND c.id::text = m.row_id
       AND c.client_id = m.old_label AND c.version = m.expected_version;
    GET DIAGNOSTICS changed_cards = ROW_COUNT;

    IF changed_notes + changed_cards = 0 OR
       changed_notes + changed_cards <> (SELECT count(*) FROM pg_temp.chacha_owner_map) THEN
        RAISE EXCEPTION 'Legacy owner mapping mismatch. Review the entire batch.';
    END IF;
    INSERT INTO public.note_graph_dirty(owner_user_id, note_id)
        SELECT owner_id, row_id FROM pg_temp.chacha_owner_map WHERE kind = 'notes';
    PERFORM public.notes_graph_bump_revision(owner_id)
        FROM (SELECT DISTINCT owner_id FROM pg_temp.chacha_owner_map WHERE kind = 'notes') AS owners;
END
$repair$;
