import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const repo = fileURLToPath(new URL("../../", import.meta.url));
const helper = "Helper_Scripts/run-frontend-integration.sh";
const web = "apps/tldw-frontend";
const admin = "admin-ui";

// Use the shipping package scripts. Replace only external processes and give
// each frontend its own assertion so an admin-only pass cannot stand in for WebUI.
function fixture(t) {
  const root = mkdtempSync(path.join(tmpdir(), "frontend integration-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const bin = path.join(root, "bin");
  mkdirSync(bin);
  mkdirSync(path.join(root, "Helper_Scripts"));
  copyFileSync(path.join(repo, helper), path.join(root, helper));

  function executable(file, body) {
    writeFileSync(file, "#!/usr/bin/env bash\n" + body, { mode: 0o755 });
  }
  executable(path.join(bin, "curl"), `echo "GET \${!#}" >> "$TRACE"
    if [[ \${!#} == */ready ]]; then echo "$READY_CODE"; else echo "$PROVIDERS_CODE"; fi`);
  executable(path.join(bin, "docker"), 'echo "docker $*" >> "$TRACE"');
  executable(path.join(bin, "python"), `echo "python $* in \${PWD##*/}" >> "$TRACE"
    if [[ "$2" == uvicorn ]]; then exec sleep 5; fi
    exit "$PYTEST_STATUS"`);

  for (const dir of [web, admin]) {
    const pkg = path.join(root, dir);
    mkdirSync(path.join(pkg, "node_modules", ".bin"), { recursive: true });
    copyFileSync(path.join(repo, dir, "package.json"), path.join(pkg, "package.json"));
    writeFileSync(path.join(pkg, "package-canary.cjs"), `
      const test = require("node:test");
      const assert = require("node:assert/strict");
      test(${JSON.stringify(dir + " package assertion")}, () => {
        assert.equal(require("node:fs").realpathSync(process.cwd()),
          require("node:fs").realpathSync(${JSON.stringify(pkg)}));
      });
    `);
    executable(path.join(pkg, "node_modules", ".bin", "vitest"), `
      echo "vitest $* in \${PWD##*/} via \${npm_config_user_agent%%/*}" >> "$TRACE"
      [[ "$*" == run ]] || exit 90
      "$NODE_BIN" --test package-canary.cjs || exit $?
      exit "$FRONTEND_STATUS"`);
  }

  return function run(cwd, command, args, overrides = {}) {
    const trace = path.join(root, "events");
    writeFileSync(trace, "");
    const result = spawnSync(command, args, {
      cwd: path.join(root, cwd), encoding: "utf8", timeout: 15_000,
      env: {
        PATH: bin + path.delimiter + process.env.PATH, HOME: root, NODE_BIN: process.execPath,
        TRACE: trace, READY_CODE: "200", PROVIDERS_CODE: "503", PYTEST_STATUS: "0", FRONTEND_STATUS: "0",
        TLDW_X_API_KEY: "synthetic-harness-fixture", TLDW_BACKEND_WAIT_SECS: "1",
        TLDW_DOCKER_COMPOSE: "fixture-compose.yml", ...overrides,
      },
    });
    assert.ifError(result.error);
    return { status: result.status, output: result.stdout + result.stderr, events: readFileSync(trace, "utf8") };
  };
}

test("the WebUI package runs its own terminating suite and can reuse a backend", (t) => {
  const result = fixture(t)(web, "npm", ["run", "test:integration", "--", "--skip-backend", "--no-backend-tests"]);
  assert.equal(result.status, 0, result.output);
  assert.match(result.output, /apps\/tldw-frontend package assertion/);
  assert.match(result.events, /^GET http:\/\/127\.0\.0\.1:8000\/ready\nvitest run in tldw-frontend via npm\n$/);
});

test("the documented Bun command forwards flags, runs backend tests and returns a frontend failure", {
  skip: spawnSync("bun", ["--version"]).error?.code === "ENOENT",
}, (t) => {
  const result = fixture(t)(web, "bun", ["run", "test:integration", "--", "--skip-backend"], { FRONTEND_STATUS: "23" });
  assert.equal(result.status, 23, result.output);
  assert.match(result.output, /apps\/tldw-frontend package assertion/);
  assert.match(result.events, /python -m pytest -m integration -v in .+\nvitest run in tldw-frontend via bun\n$/);
});

test("standalone root and admin invocations retain the admin suite", (t) => {
  const run = fixture(t);
  for (const [cwd, script] of [[".", helper], [admin, "../" + helper]]) {
    const result = run(cwd, "bash", [script, "--backend-uvicorn", "--no-backend-tests"]);
    assert.equal(result.status, 0, result.output);
    assert.match(result.output, /admin-ui package assertion/);
    assert.match(result.events, /python -m uvicorn tldw_Server_API\.app\.main:app /);
    assert.match(result.output, /Stopping backend \(pid=\d+\)/);
  }
});

test("a backend test failure stops the run and cleans up an owned Compose backend", (t) => {
  const result = fixture(t)(web, "npm", ["run", "test:integration", "--", "--backend-docker", "--backend-tests"], {
    READY_CODE: "503", PROVIDERS_CODE: "200", PYTEST_STATUS: "31",
  });
  assert.equal(result.status, 31, result.output);
  assert.match(result.events, /docker compose -f fixture-compose.yml up -d --build/);
  assert.match(result.events, /GET http:\/\/127\.0\.0\.1:8000\/api\/v1\/llm\/providers/);
  assert.match(result.events, /docker compose -f fixture-compose.yml down -v\n$/);
  assert.doesNotMatch(result.events, /vitest/);
});

test("readiness failure respects keep-backend and skips both test suites", (t) => {
  const result = fixture(t)(web, "npm", ["run", "test:integration", "--", "--backend-docker", "--keep-backend"], {
    READY_CODE: "503",
  });
  assert.equal(result.status, 1, result.output);
  assert.match(result.output, /Backend did not respond in time/);
  assert.match(result.events, /docker compose -f fixture-compose.yml up -d --build/);
  assert.doesNotMatch(result.events, /down -v|python|vitest/);
});
