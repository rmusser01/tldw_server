"""Schema-owner migration of the tenant-scoped Library original change journal."""

from __future__ import annotations

from typing import Any

# The optional extension has its own read-only runtime probe. Existing v27 homes
# continue ordinary content operations until their schema owner installs it.
_ACTOR = "NULLIF(current_setting('app.current_user_id', true), '')"


def ready(backend: Any, conn=None) -> bool:
    """Check installed owner, forced policies, active capture triggers and runtime grants."""
    if backend is None:
        return False
    return bool(
        backend.execute(
            """
        SELECT
          (SELECT count(*)=4 AND bool_and(c.relrowsecurity AND c.relforcerowsecurity)
           FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
           WHERE n.nspname='public' AND c.relname IN
               ('media_original_homes','media_original_enrollments','media_original_log','media_original_receipts')
             AND EXISTS(SELECT FROM pg_policy p WHERE p.polrelid=c.oid AND p.polname='original_owner')) AND
          (SELECT count(*)=2 FROM pg_trigger WHERE tgname IN ('media_original_catalog_v1','media_original_file_v1')
            AND tgenabled IN ('O','A') AND tgrelid IN (to_regclass('public.media'),to_regclass('public.mediafiles'))) AND
          has_table_privilege(current_user,to_regclass('public.media_original_events'),'SELECT') AND
          has_table_privilege(current_user,to_regclass('public.media_original_writes'),'SELECT') AND
          has_table_privilege(current_user,to_regclass('public.media_original_writes'),'INSERT') AND
          has_table_privilege(current_user,to_regclass('public.media_original_homes'),'UPDATE') AND
          has_table_privilege(current_user,to_regclass('public.media_original_log'),'INSERT') AND
          has_table_privilege(current_user,to_regclass('public.media_original_enrollments'),'SELECT') AND
          has_function_privilege(current_user,to_regprocedure('public.media_original_enable_v1(text,text)'),'EXECUTE')
    """,
            connection=conn,
        ).scalar
    )


def install(db: Any, conn: Any) -> None:
    """Run only on the existing schema-owner bootstrap/migration path."""
    if ready(db.backend, conn):
        return
    execute = conn.execute
    # One owner row serializes revisions by commit, including ordinary native
    # writers. A global sequence can issue a lower cursor to a later commit.
    execute("""CREATE TABLE IF NOT EXISTS public.media_original_homes(
        owner_id text PRIMARY KEY, dataset text NOT NULL, revision bigint NOT NULL DEFAULT 0)""")
    execute("""CREATE TABLE IF NOT EXISTS public.media_original_enrollments(
        user_id text NOT NULL REFERENCES public.media_original_homes(owner_id),dataset text NOT NULL,device text NOT NULL,
        PRIMARY KEY(user_id,dataset,device))""")
    execute("""CREATE TABLE IF NOT EXISTS public.media_original_log(
        owner_id text NOT NULL REFERENCES public.media_original_homes, seq bigint NOT NULL,media_uuid text NOT NULL,
        personal boolean NOT NULL,purged boolean NOT NULL, PRIMARY KEY(owner_id,seq))""")
    execute(
        """CREATE INDEX IF NOT EXISTS media_original_latest ON public.media_original_log(owner_id,media_uuid,seq DESC)"""
    )
    execute(f"""CREATE TABLE IF NOT EXISTS public.media_original_receipts(
        owner_id text NOT NULL DEFAULT {_ACTOR} REFERENCES public.media_original_homes,
        device text NOT NULL,mutation text NOT NULL,proof text NOT NULL,entry text NOT NULL,
        PRIMARY KEY(owner_id,device,mutation))""")
    for table, col in (
        ("media_original_homes", "owner_id"),
        ("media_original_enrollments", "user_id"),
        ("media_original_log", "owner_id"),
        ("media_original_receipts", "owner_id"),
    ):
        # Identifiers are migration constants.
        execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY")
        execute(f"ALTER TABLE public.{table} FORCE ROW LEVEL SECURITY")
        execute(f"DROP POLICY IF EXISTS original_owner ON public.{table}")
        execute(
            f"CREATE POLICY original_owner ON public.{table} USING ({col} = {_ACTOR}) WITH CHECK ({col} = {_ACTOR})"
        )
    execute("""CREATE OR REPLACE VIEW public.media_original_events WITH (security_barrier=true) AS
        SELECT seq,media_uuid,personal,purged FROM public.media_original_log WHERE owner_id=NULLIF(current_setting('app.current_user_id',true),'')""")
    execute("""CREATE OR REPLACE VIEW public.media_original_writes WITH (security_barrier=true) AS
        SELECT device,mutation,proof,entry FROM public.media_original_receipts WHERE owner_id=NULLIF(current_setting('app.current_user_id',true),'')
        WITH CASCADED CHECK OPTION""")

    execute("""CREATE OR REPLACE FUNCTION public.media_original_emit_v1(actor text, uid text, personal boolean, purged boolean)
    RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,public AS $$
    DECLARE n bigint; prior text := current_setting('app.current_user_id',true);
    BEGIN
      IF actor IS NULL THEN RETURN; END IF;
      PERFORM pg_advisory_xact_lock(hashtextextended('tldw-media-original/'||actor,0));
      -- Native admin/background mutations can affect a different owner's Media
      -- row. Only the trigger derives this argument from OLD/NEW.
      PERFORM set_config('app.current_user_id',actor,true);
      UPDATE public.media_original_homes SET revision=revision+1 WHERE owner_id=actor RETURNING revision INTO n;
      IF FOUND THEN
        INSERT INTO public.media_original_log VALUES(actor,n,uid,personal,purged);
      END IF;
      PERFORM set_config('app.current_user_id',coalesce(prior,''),true);
    END $$""")
    execute("REVOKE ALL ON FUNCTION public.media_original_emit_v1(text,text,boolean,boolean) FROM PUBLIC")
    execute("""CREATE OR REPLACE FUNCTION public.media_original_enable_v1(home text, dev text)
    RETURNS boolean LANGUAGE plpgsql SECURITY INVOKER SET search_path=pg_catalog,public AS $$
    DECLARE actor text := NULLIF(current_setting('app.current_user_id',true),''); found_home text;
    BEGIN
      IF actor IS NULL THEN RETURN false; END IF;
      PERFORM pg_advisory_xact_lock(hashtextextended('tldw-media-original/'||actor,0));
      SELECT dataset INTO found_home FROM public.media_original_homes WHERE owner_id=actor;
      IF FOUND AND found_home<>home THEN RETURN false; END IF;
      IF found_home IS NULL THEN
        INSERT INTO public.media_original_homes(owner_id,dataset) VALUES(actor,home);
        INSERT INTO public.media_original_log(owner_id,seq,media_uuid,personal,purged)
          SELECT actor,row_number() OVER (ORDER BY id),uuid,true,deleted FROM public.media
          WHERE coalesce(visibility,'personal')='personal' AND team_id IS NULL AND org_id IS NULL
            AND system_operation_id IS NULL AND coalesce(owner_user_id::text,client_id)=actor;
        UPDATE public.media_original_homes SET revision=coalesce((SELECT max(seq) FROM public.media_original_log
            WHERE owner_id=actor),0) WHERE owner_id=actor;
      END IF;
      INSERT INTO public.media_original_enrollments VALUES(actor,home,dev) ON CONFLICT DO NOTHING;
      RETURN true;
    END $$""")
    execute("""CREATE OR REPLACE FUNCTION public.media_original_catalog_v1() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,public AS $$
    DECLARE old_actor text; new_actor text;
    BEGIN
      IF TG_OP<>'INSERT' AND coalesce(OLD.visibility,'personal')='personal' AND OLD.org_id IS NULL
          AND OLD.team_id IS NULL AND OLD.system_operation_id IS NULL THEN
        old_actor:=coalesce(OLD.owner_user_id::text,OLD.client_id);
      END IF;
      IF TG_OP<>'DELETE' AND coalesce(NEW.visibility,'personal')='personal' AND NEW.org_id IS NULL
          AND NEW.team_id IS NULL AND NEW.system_operation_id IS NULL THEN
        new_actor:=coalesce(NEW.owner_user_id::text,NEW.client_id);
      END IF;
      IF TG_OP='UPDATE' AND old_actor IS NOT DISTINCT FROM new_actor AND
          (OLD.title,OLD.type,OLD.author,OLD.is_trash,OLD.deleted) IS NOT DISTINCT FROM
          (NEW.title,NEW.type,NEW.author,NEW.is_trash,NEW.deleted) THEN RETURN NULL; END IF;
      IF old_actor IS NOT NULL AND old_actor IS DISTINCT FROM new_actor THEN
        PERFORM public.media_original_emit_v1(old_actor,OLD.uuid,TG_OP='DELETE',TG_OP='DELETE');
      END IF;
      IF new_actor IS NOT NULL THEN
        PERFORM public.media_original_emit_v1(new_actor,NEW.uuid,true,NEW.deleted);
      END IF;
      RETURN NULL;
    END $$""")
    execute("""CREATE OR REPLACE FUNCTION public.media_original_file_v1() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,public AS $$
    DECLARE changed public.mediafiles; parent public.media;
    BEGIN
      IF TG_OP='DELETE' THEN changed:=OLD; ELSE changed:=NEW; END IF;
      IF changed.file_type<>'original' OR EXISTS(SELECT FROM public.mediafiles WHERE media_id=changed.media_id
          AND file_type='original' AND NOT deleted AND id>changed.id) THEN RETURN NULL; END IF;
      SELECT * INTO parent FROM public.media WHERE id=changed.media_id;
      IF FOUND AND coalesce(parent.visibility,'personal')='personal' AND parent.org_id IS NULL
          AND parent.team_id IS NULL AND parent.system_operation_id IS NULL AND NOT parent.deleted THEN
        PERFORM public.media_original_emit_v1(coalesce(parent.owner_user_id::text,parent.client_id),parent.uuid,true,false);
      END IF;
      RETURN NULL;
    END $$""")
    execute("DROP TRIGGER IF EXISTS media_original_catalog_v1 ON public.media")
    execute("""CREATE TRIGGER media_original_catalog_v1 AFTER INSERT OR UPDATE OR DELETE ON public.media
        FOR EACH ROW EXECUTE FUNCTION public.media_original_catalog_v1()""")
    execute("DROP TRIGGER IF EXISTS media_original_file_v1 ON public.mediafiles")
    execute("""CREATE TRIGGER media_original_file_v1 AFTER INSERT OR UPDATE OR DELETE ON public.mediafiles
        FOR EACH ROW EXECUTE FUNCTION public.media_original_file_v1()""")

    execute("REVOKE ALL ON FUNCTION public.media_original_catalog_v1() FROM PUBLIC")
    execute("REVOKE ALL ON FUNCTION public.media_original_file_v1() FROM PUBLIC")
    from psycopg import sql

    for grant in conn.execute("""
        SELECT grantee FROM information_schema.role_table_grants
        WHERE table_schema='public' AND table_name='media' AND grantee<>current_user AND grantee<>'PUBLIC'
        GROUP BY grantee HAVING count(DISTINCT privilege_type) FILTER (
            WHERE privilege_type IN ('SELECT','INSERT','UPDATE','DELETE'))=4
    """).fetchall():
        role = sql.Identifier(grant["grantee"])
        execute(sql.SQL("GRANT SELECT,INSERT,UPDATE ON public.media_original_homes TO {}").format(role))
        execute(
            sql.SQL(
                "GRANT SELECT,INSERT ON public.media_original_enrollments,public.media_original_log,public.media_original_writes TO {}"
            ).format(role)
        )
        execute(sql.SQL("GRANT SELECT ON public.media_original_events TO {}").format(role))
