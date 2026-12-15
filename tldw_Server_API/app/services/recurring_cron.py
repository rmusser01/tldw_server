"""Deliver the selected APScheduler 3 cron instants to their queue callbacks."""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, timedelta, timezone

from apscheduler.events import EVENT_JOB_EXECUTED, EVENT_JOB_MISSED, JobExecutionEvent
from apscheduler.executors.asyncio import AsyncIOExecutor, run_coroutine_job
from apscheduler.executors.base import MaxInstancesReachedError
from apscheduler.job import Job
from apscheduler.triggers.cron import CronTrigger


class RecurringCronTrigger(CronTrigger):
    """Spread a schedule across its jitter window by a repeatable UTC time offset."""

    delay = timedelta(0)

    @staticmethod
    def grace_cutoff(now: datetime, seconds: int) -> datetime:
        """Zero allows the delivery second itself, with no later catch-up."""
        if seconds == 0:
            return now.replace(microsecond=0)
        return now - timedelta(seconds=seconds)

    def spread(self, schedule_id: str, seconds: int) -> None:
        self.jitter = seconds or None
        digest = hashlib.sha256(schedule_id.encode()).digest()
        self.delay = timedelta(seconds=int.from_bytes(digest[:8], "big") % (seconds + 1))

    def nominal_time(self, due: datetime) -> datetime:
        return due.astimezone(timezone.utc) - self.delay

    def delivery_time(self, nominal: datetime) -> datetime:
        return (nominal.astimezone(timezone.utc) + self.delay).astimezone(self.timezone)

    def _apply_jitter(self, next_fire_time, jitter, now):
        # Apply the phase once, after CronTrigger resolves the calendar and DST.
        return next_fire_time

    def get_next_fire_time(self, previous_fire_time, now):
        previous = self.nominal_time(previous_fire_time) if previous_fire_time else None
        nominal = super().get_next_fire_time(previous, self.nominal_time(now))
        if nominal is None:
            return None
        return self.delivery_time(nominal)


def occurrence_key(tenant: str, owner: int, schedule_id: str, instant: datetime) -> str:
    if instant.tzinfo is None:
        raise ValueError("An occurrence must have a time zone")
    key = json.dumps([tenant, owner, schedule_id, instant.astimezone(timezone.utc).isoformat()])
    return "recurring:" + hashlib.sha256(key.encode()).hexdigest()


class RecurringCronExecutor(AsyncIOExecutor):
    """Use APScheduler's own grace/error checks and forward each selected run time."""

    def __init__(self, confirm):
        super().__init__()
        self.confirm = confirm

    def active(self, schedule_id: str) -> bool:
        return bool(self._instances.get(schedule_id))

    def submit_job(self, job, run_times):
        try:
            super().submit_job(job, run_times)
        except MaxInstancesReachedError:
            # APScheduler advances the same timer after a max-instance skip.
            # Preserve that decision even when the previous instance finishes later.
            self._confirm_times(job, job.next_run_time, run_times[-1])
            raise

    def _confirm_times(self, job, expected, last):
        trigger = job.trigger
        if isinstance(trigger, RecurringCronTrigger):
            following = trigger.get_next_fire_time(last, last.astimezone(timezone.utc) + timedelta(microseconds=1))
            if following is not None:
                self.confirm(job, trigger.nominal_time(expected), trigger.nominal_time(following))

    def _do_submit_job(self, job, run_times):
        # APScheduler updates job.next_run_time just after this call. The start
        # of the batch can precede run_times[0] when the scheduler coalesced it.
        expected = job.next_run_time
        trigger = job.trigger

        async def run_batch():
            events = []
            first = expected
            for due in run_times:
                nominal = trigger.nominal_time(due) if isinstance(trigger, RecurringCronTrigger) else due
                bound = Job(
                    job._scheduler,
                    id=job.id,
                    name=job.name,
                    func=job.func,
                    args=job.args,
                    trigger=trigger,
                    kwargs={**job.kwargs, "scheduled_for": nominal},
                    misfire_grace_time=job.misfire_grace_time,
                )
                # Only our cron registration uses None for zero grace. Compare
                # delivery time (including jitter), not the nominal UTC slot.
                if (
                    isinstance(trigger, RecurringCronTrigger)
                    and bound.misfire_grace_time is None
                    and due < trigger.grace_cutoff(datetime.now(timezone.utc), 0)
                ):
                    event = JobExecutionEvent(EVENT_JOB_MISSED, job.id, job._jobstore_alias, due)
                else:
                    [event] = await run_coroutine_job(bound, job._jobstore_alias, [due], self._logger.name)
                events.append(event)
                if event.code == EVENT_JOB_MISSED or (event.code == EVENT_JOB_EXECUTED and event.retval is not False):
                    self._confirm_times(job, first, due)
                first = trigger.get_next_fire_time(due, due.astimezone(timezone.utc) + timedelta(microseconds=1))
            return events

        def finished(future):
            self._pending_futures.discard(future)
            try:
                events = future.result()
            except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 -- APScheduler must release every instance
                self._run_job_error(job.id, exc, exc.__traceback__)
            else:
                self._run_job_success(job.id, events)

        future = self._eventloop.create_task(run_batch())
        self._pending_futures.add(future)
        future.add_done_callback(finished)
