"""Bounded shutdown of owned OCR children and their isolated process groups."""

from __future__ import annotations

import os
import signal
import time
from dataclasses import dataclass, field
from subprocess import Popen  # nosec B404 - verify the handle before using its process group
from typing import Any

import psutil
from loguru import logger


def _owned_group(process: Any, *, isolated_session: bool = False) -> int | None:
    """Only a dedicated session leader started by this process may own a group."""
    if os.name != "posix" or not isinstance(process, Popen) or process.returncode is not None:
        return None
    pid = process.pid
    if pid <= 1:
        return None
    try:
        own_pgrp = os.getpgrp()
    except OSError:
        return None
    if pid == own_pgrp:
        return None
    try:
        if os.getsid(pid) == pid and os.getpgid(pid) == pid:
            return pid
    except ProcessLookupError:
        # A fast launcher started with start_new_session=True may already be a zombie
        # before inspection. Because process.returncode is still None, the PID has not
        # been reaped or reused; preserve the group if isolated or if pgroup pid exists.
        if isolated_session:
            return pid
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return None
        except OSError:
            return pid
        return pid
    except OSError:
        return pid if isolated_session else None
    return None


@dataclass(eq=False)
class OwnedChild:
    """Remember the group while the leader is still alive, even across a later poll()."""

    process: Any
    isolated_session: bool = False
    group: int | None = field(init=False)
    descendants: list[psutil.Process] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.group = _owned_group(self.process, isolated_session=self.isolated_session)

    def _group_present(self) -> bool:
        group = self.group
        if group is None:
            return False
        # A reaped leader's PID may have been reused. A surviving group has
        # no process with the leader's PID, even if descendants still run.
        if self.process.returncode is not None:
            try:
                os.getpgid(group)
            except ProcessLookupError:
                pass
            except OSError:
                self.group = None
                return False
            else:
                self.group = None
                return False
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            self.group = None
            return False
        except OSError:
            return True
        return True

    def running(self) -> bool:
        """Popen.poll reaps our immediate child. Its exit does not imply group exit."""
        try:
            leader_alive = self.process.poll() is None
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            leader_alive = False
        return leader_alive or self._group_present() or any(child.is_running() for child in self.descendants)

    def signal(self, *, force: bool) -> None:
        """Prefer a private process group. Never signal the application's own group."""
        if self._group_present() and (group := self.group) is not None:
            try:
                os.killpg(group, signal.SIGKILL if force else signal.SIGTERM)
                return
            except OSError:
                logger.warning("Unable to signal the OCR process group")
        if os.name == "nt" and isinstance(self.process, Popen):
            self._signal_windows_descendants(force)
        try:
            if self.process.poll() is None:
                if force:
                    self.process.kill()
                else:
                    self.process.terminate()
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("OCR process signal failed ({})", type(exc).__name__)

    def _signal_windows_descendants(self, force: bool) -> None:
        # Windows has no killpg. Retain descendant handles before the parent exits.
        if not force and self.process.poll() is None:
            try:
                self.descendants = psutil.Process(self.process.pid).children(recursive=True)
            except psutil.Error as exc:
                logger.warning("OCR child enumeration failed ({})", type(exc).__name__)
        for child in self.descendants:
            try:
                if force:
                    child.kill()
                else:
                    child.terminate()
            except psutil.NoSuchProcess:
                continue
            except psutil.Error as exc:
                logger.warning("OCR descendant signal failed ({})", type(exc).__name__)


def stop_children(children: list[OwnedChild], timeout: float) -> list[OwnedChild]:
    """Signal all runtimes together, reserving part of a single deadline for forced exit."""
    start = time.monotonic()
    budget = max(0.0, timeout)
    remaining = children
    for force, deadline in ((False, start + budget * 0.7), (True, start + budget)):
        for child in remaining:
            child.signal(force=force)
        while remaining:
            remaining = [child for child in remaining if child.running()]
            delay = deadline - time.monotonic()
            if not remaining or delay <= 0:
                break
            time.sleep(min(delay, 0.02))
    return remaining
