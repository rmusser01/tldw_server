"""Run the opt-in workspace clone acceptance against isolated, local services."""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import subprocess  # nosec B404 - dedicated CLI launches local services without a shell
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WEB = ROOT / "apps/tldw-frontend"
# No service may use the checkout's own databases; see runtime.build_env.
SHARED_STORAGE = (ROOT / "Databases", ROOT / "tldw_Server_API/Databases")

INDEX = ["start", "index:ok"]
QUERY = ["start", "query:ok"]
# Exact provider entries added by each action. "miss" depends on the receipt: see verify_calls.
CALLS: dict[str, list[str]] = {
    "create": [],
    "cancel": [],
    "fail": ["start", "index:unavailable"],
    "retry": INDEX,
    "verify": [],
    "ingest": [],
    "ready": QUERY,
    "hit": QUERY,
    "hide": [],
    "restore": [],
    "restored": [],
    "negative": QUERY,
    "lost": [],
    "rebuild": INDEX,
    "rebuilt": QUERY,
}


def check_calls(root: Path, expected: list[str]) -> None:
    """Require the whole scenario's ledger, so no interval between checks goes unseen."""
    actual = (root / "calls").read_text(encoding="ascii").splitlines()
    if actual != expected:
        raise RuntimeError(f"Unexpected provider calls: {actual[-6:]}, expected {expected[-6:]}")


def verify_calls(root: Path, expected: list[str], action: str) -> list[str]:
    """Return the cumulative ledger only if this action added exactly its known calls."""
    if action == "miss":
        # Without a publication receipt, scoped retrieval stops before embedding the query.
        # Hiding rows leaves the receipt valid, so the query is embedded and finds nothing.
        added = QUERY if "index:ok" in expected else []
    elif action in CALLS:
        added = CALLS[action]
    else:
        raise RuntimeError(f"Unknown acceptance action: {action}")
    expected = expected + added
    check_calls(root, expected)
    return expected


def scenario(step: Callable[[str, str], None]) -> None:
    """Exercise the same recipient copy through loss, restoration and rebuilding."""
    step("seed", "create")
    step("ui", "cancel")
    step("ui", "fail")
    step("oracle", "miss")
    step("ui", "retry")
    step("seed", "verify")
    step("restart", "ingest")
    step("ui", "ready")
    step("oracle", "hit")
    for restore in (True, False):
        step("oracle", "hide")
        step("oracle", "miss")
        if restore:
            # Confirming damage invalidates the receipt. Restore the exact
            # rows before a free check in this independent branch.
            step("oracle", "restore")
            step("ui", "restored")
            step("oracle", "hit")
        else:
            step("ui", "negative")
            step("ui", "lost")
            step("ui", "rebuild")
            step("oracle", "rebuilt")


def _loopback() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"


class Run:
    """Own only child processes launched by this invocation."""

    def __init__(self, root: Path) -> None:
        from .runtime import build_env, commands

        self.root = root
        self.expected: list[str] = []
        (root / ".vector-uat").touch(mode=0o600)
        (root / "calls").touch(mode=0o600)
        self.api, self.web, self.embed, self.cdp = (_loopback() for _ in range(4))
        os.environ.update(
            TLDW_VECTOR_UAT_DIR=str(root),
            TLDW_VECTOR_UAT_API=self.api,
            TLDW_VECTOR_UAT_WEB=self.web,
            TLDW_VECTOR_UAT_EMBED=self.embed + "/v1/embeddings",
            TLDW_VECTOR_UAT_CDP=self.cdp,
        )
        self.env = build_env()
        self.commands = commands()
        self.provider_env = {
            **self.env,
            "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub")),
            "OMP_NUM_THREADS": "1",
        }
        self.services: dict[str, subprocess.Popen[bytes]] = {}
        self.web_env = {
            **{
                k: v
                for k, v in os.environ.items()
                if k.startswith("TLDW_VECTOR_UAT_") or k in {"HOME", "PATH", "TMPDIR", "LANG", "USER"}
            },
            "NEXT_PUBLIC_API_URL": self.api,
            "NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE": "advanced",
            "NEXT_TELEMETRY_DISABLED": "1",
            # The production profile would discard NEXT_PUBLIC_API_URL.
            "TLDW_BUILD_PROFILE": "development",
            "TLDW_WEB_AUTOSTART": "false",
            "TLDW_WEB_URL": self.web,
        }

    def start(self, name: str, ready: str | None = None) -> None:
        """Wait for the server we started and fail on early process exit."""
        with (self.root / f"{name}.log").open("ab") as log:
            proc = subprocess.Popen(  # nosec B603 - explicit local service argv, no request input
                self.commands[name],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=WEB if name in {"build", "web"} else ROOT,
                env=self.provider_env
                if name == "provider"
                else (self.web_env if name in {"build", "web", "chrome"} else self.env),
            )
        self.services[name] = proc
        if ready:
            self.wait(name, ready)

    def build(self) -> None:
        """Compile every route now; a dev server would evict and recompile them between steps."""
        self.start("build")
        if self.services["build"].wait(timeout=1800):
            raise RuntimeError("WebUI build failed")
        self.stop("build")
        print("web built", flush=True)

    def wait(self, name: str, ready: str) -> None:
        """Check readiness without exposing application response bodies."""
        proc = self.services[name]

        async def respond() -> None:
            """Keep at most one request outstanding."""
            async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
                while True:
                    with suppress(httpx.HTTPError):
                        if (await client.get(ready)).is_success:
                            return
                    await asyncio.sleep(1)

        async def watch() -> bool:
            """Notice an exited process while its request is still outstanding."""
            request = asyncio.create_task(respond())
            deadline = time.monotonic() + 600
            while not request.done() and proc.poll() is None and time.monotonic() < deadline:
                await asyncio.wait({request}, timeout=1)
            if request.done():
                request.result()
                return True
            return False

        if not asyncio.run(watch()):
            raise RuntimeError(f"{name} unavailable")
        print(f"{name} ready", flush=True)

    def stop(self, name: str) -> None:
        """Stop this child's process group, including Next's worker."""
        proc = self.services[name]
        if proc.poll() is None:
            # The group may vanish between these checks; macOS reports a dying one as EPERM.
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        # Children can outlive their leader. Its group ID may be reused by then, so match our directory too.
        for child in psutil.process_iter():
            with suppress(ProcessLookupError, PermissionError, psutil.Error):
                if os.getpgid(child.pid) == proc.pid and child.environ().get("TLDW_VECTOR_UAT_DIR") == str(self.root):
                    child.kill()
        # Forget it only now, so an interrupted stop is retried during cleanup.
        del self.services[name]

    def alive(self, name: str) -> None:
        """Presence in Jobs outlives its process, so check the process as well."""
        if self.services[name].poll() is not None:
            raise RuntimeError(f"{name} exited")

    def run_command(self, log_name: str, cmd: list[str], cwd: Path, env: dict[str, str]) -> str | None:
        """Describe a failure for the caller to raise; the original exception would print private paths."""
        with (self.root / f"{log_name}.log").open("ab") as log:
            try:
                subprocess.run(  # nosec B603 - fixed scenario commands and scripts
                    cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900, check=True
                )
            except subprocess.CalledProcessError as exc:
                return f"failed with exit code {exc.returncode}"
            except subprocess.TimeoutExpired:
                return "timed out"
        return None

    def start_ingest(self) -> None:
        """Launch the ingest worker and wait for its own presence; without it the server offers no action."""
        launched = time.time()
        self.start("ingest")
        self.alive("ingest")
        cmd = [sys.executable, str(HERE / "heartbeat.py"), str(launched)]
        failure = self.run_command("ingest-heartbeat", cmd, ROOT, self.env)
        self.alive("ingest")
        if failure:
            raise RuntimeError("ingest worker did not register")
        print("ingest ready", flush=True)

    def check_storage(self) -> None:
        """Fail if any process in a service's group has the checkout's databases open."""
        groups = {proc.pid: name for name, proc in self.services.items()}
        for pid in psutil.pids():
            # Processes may exit while being listed; an unreadable service must still fail.
            with suppress(ProcessLookupError, PermissionError, psutil.NoSuchProcess):
                name = groups.get(os.getpgid(pid))
                if name is None:
                    continue
                for file in psutil.Process(pid).open_files():
                    if any(Path(file.path).is_relative_to(shared) for shared in SHARED_STORAGE):
                        raise RuntimeError(f"{name} opened checkout storage: {file.path}")

    def step(self, kind: str, action: str) -> None:
        """Isolate every vector probe and browser session from prior caches."""
        print(kind, action, flush=True)
        self.check_storage()
        check_calls(self.root, self.expected)
        browser = kind == "ui"
        env = {**self.web_env, "TLDW_VECTOR_UAT_STEP": action} if browser else self.env
        if kind == "restart":
            self.stop("ingest")
            self.start_ingest()
            self.passed(action)
            return
        if browser:
            cmd = [
                "./node_modules/.bin/playwright",
                "test",
                "research-workspace.vector-index.live.spec.ts",
                "--project=chromium",
                "--workers=1",
                "--trace=off",
                "--reporter=line",
                f"--output={self.root / 'playwright'}",
            ]
        else:
            cmd = [sys.executable, str(HERE / f"{kind}.py")]
            if action != "create":
                cmd.append(action)
        if action == "hide":
            # No writer or persistent reader can retain a handle across loss.
            for name in ("clone", "ingest", "api"):
                self.stop(name)
        if browser and "api" not in self.services:
            self.start("api", self.api + "/health")
            self.start("clone")
            self.start_ingest()
        outage = self.root / "unavailable"
        if action == "fail":
            outage.touch()
        try:
            failure = self.run_command(f"{kind}-{action}", cmd, WEB if browser else ROOT, env)
        finally:
            outage.unlink(missing_ok=True)
        if failure:
            raise RuntimeError(f"{kind} {action} {failure}")
        if browser and not (self.root / f"passed-{action}").is_file():
            raise RuntimeError("Browser step did not finish its assertions")
        self.passed(action)

    def passed(self, action: str) -> None:
        """Account for exactly this action's provider calls."""
        self.expected = verify_calls(self.root, self.expected, action)
        print(f"passed {action}; cumulative local calls {self.expected.count('start')}", flush=True)

    def execute(self) -> None:
        """Use only headless Chrome with a disposable profile and loopback CDP."""
        self.commands.update(
            provider=[sys.executable, str(HERE / "provider.py")],
            chrome=[
                os.environ.get("CHROME_BIN", "google-chrome"),
                "--headless=new",
                f"--user-data-dir={self.root / 'chrome'}",
                "--disable-background-networking",
                "--no-first-run",
                f"--remote-debugging-port={urlsplit(self.cdp).port}",
            ],
            build=["node", "scripts/build-with-profile.mjs", "--bundler=turbopack"],
            web=["./node_modules/.bin/next", "start", "-H", "127.0.0.1", "-p", str(urlsplit(self.web).port)],
        )
        try:
            self.build()
            self.start("provider")
            self.start("web")
            self.start("api", self.api + "/health")
            self.start("clone")
            self.start_ingest()
            self.start("chrome", self.cdp + "/json/version")
            self.wait("provider", self.embed + "/health")
            self.wait("web", self.web + "/research-workspace")
            scenario(self.step)
            self.check_storage()
            # Drain every caller, so a call made after the last step cannot be missed.
            for name in ("clone", "ingest", "api"):
                self.stop(name)
            check_calls(self.root, self.expected)
        except Exception:
            if "--diagnose" in sys.argv and sys.stdin.isatty():
                input("Failed. Inspect private diagnostics, then press Return to clean up.")
            raise
        finally:
            for number in (signal.SIGTERM, signal.SIGINT):
                signal.signal(number, signal.SIG_IGN)  # Finish cleanup once it has begun.
            stuck = []
            for name in reversed(list(self.services)):
                try:
                    self.stop(name)
                except Exception:  # noqa: BLE001 - every other service must still be stopped
                    stuck.append(name)
            if stuck:
                raise RuntimeError(f"could not stop {', '.join(stuck)}")


def main() -> None:
    """Keep logs, profiles, credentials and storage private to one run."""
    os.umask(0o077)
    # The default action would skip cleanup, orphaning services in their own sessions.
    signal.signal(signal.SIGTERM, lambda signum, _: sys.exit(128 + signum))
    with tempfile.TemporaryDirectory(prefix="workspace-vector-") as directory:
        root = Path(directory).resolve()
        print(f"Private runtime: {root}", flush=True)
        run = Run(root)
        with tempfile.TemporaryDirectory(dir=WEB, prefix=".next-live-tier-vector-") as dist:
            run.web_env["TLDW_NEXT_DIST_DIR"] = Path(dist).name
            run.execute()


if __name__ == "__main__":
    main()
