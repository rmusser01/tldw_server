import { beforeEach, afterEach, describe, expect, it, vi } from "vitest";
const mocks = vi.hoisted(() => ({
  storage: new Map<string, unknown>(),
  set: vi.fn(),
}));
vi.mock("@/services/background-proxy", () => ({
  bgRequest: vi.fn(),
  bgStream: vi.fn(),
  bgUpload: vi.fn(),
}));
vi.mock("@/utils/safe-storage", () => ({
  createSafeStorage: () => ({
    get: async (key: string) => mocks.storage.get(key) ?? null,
    set: async (key: string, value: unknown) => {
      mocks.set(key, value);
      mocks.storage.set(key, value);
    },
    remove: async (key: string) => {
      mocks.storage.delete(key);
    },
  }),
  safeStorageSerde: {
    serializer: JSON.stringify,
    deserializer: (value: unknown) =>
      typeof value === "string" ? JSON.parse(value) : value,
  },
}));
import { getQueryAccountGeneration, getQueryClient } from "@/services/query-client";
import { TldwApiClient, tldwClient, type TldwConfig } from "../TldwApiClient";
import { tldwAuth } from "../TldwAuth";
import { createServicePromptScopeChangedError } from "../service-prompt-scope-error";
const target = {
  serverUrl: "https://auth.example.test/base",
  authMode: "multi-user" as const,
};
beforeEach(() => {
  mocks.storage.clear();
  mocks.set.mockClear();
  mocks.storage.set("tldwConfig", target);
});
afterEach(() => vi.restoreAllMocks());

const sessionConfig: TldwConfig = {
  ...target, accessToken: "fixture-access", refreshToken: "fixture-refresh",
  apiBearer: "fixture-bearer", authSource: "manual", orgId: 7,
};

describe("an account boundary from a browser with no account", () => {
  const jwt = (sub: string) => `header.${btoa(JSON.stringify({ sub }))}.signature`;
  const key = ["integrations", "personal", "overview"];
  beforeEach(() => {
    for (const name of ["VITE_TLDW_API_KEY", "VITE_TLDW_DEFAULT_API_KEY", "NEXT_PUBLIC_X_API_KEY", "NEXT_PUBLIC_API_BEARER"]) vi.stubEnv(name, "");
  });
  afterEach(() => vi.unstubAllEnvs());

  it("keeps the query client when a signed-out connection signs in", async () => {
    const before = getQueryClient();
    const generation = getQueryAccountGeneration();
    before.setQueryData(key, "anonymous");
    await new TldwApiClient().updateConfig({ accessToken: jwt("7"), refreshToken: "fixture-refresh-7", orgId: 7 });
    expect(getQueryClient()).toBe(before);
    expect(getQueryAccountGeneration()).toBe(generation);
    expect(before.getQueryData(key)).toBeUndefined();
  });

  it("keeps the query client on a never-connected browser's first connection", async () => {
    mocks.storage.clear();
    const before = getQueryClient();
    const generation = getQueryAccountGeneration();
    before.setQueryData(key, "anonymous");
    await new TldwApiClient().updateConfig({ serverUrl: target.serverUrl, authMode: "multi-user" }, () => {}, () => {});
    expect(getQueryClient()).toBe(before);
    expect(getQueryAccountGeneration()).toBe(generation);
    expect(before.getQueryData(key)).toBeUndefined();
  });

  it("replaces the query client when the stored config cannot be read before a sign-in", async () => {
    const client = new TldwApiClient();
    const internal = client.configService as unknown as {
      storage: { get: (key: string) => Promise<unknown> };
    };
    vi.spyOn(client, "initialize").mockResolvedValue(undefined);
    vi.spyOn(client, "getConfig").mockResolvedValue(target);
    // With initialize and getConfig stubbed, the first read is the pre-write account check.
    vi.spyOn(internal.storage, "get").mockRejectedValueOnce(new Error("storage unavailable"));
    const before = getQueryClient();
    const generation = getQueryAccountGeneration();
    before.setQueryData(key, "anonymous");
    await client.updateConfig({ accessToken: jwt("7"), refreshToken: "fixture-refresh-7", orgId: 7 });
    expect(getQueryClient()).not.toBe(before);
    expect(getQueryAccountGeneration()).toBe(generation + 1);
    expect(before.getQueryData(key)).toBeUndefined();
  });

  it("keeps the query client when another account signs in after a sign-out", async () => {
    mocks.storage.set("tldwConfig", { ...target, accessToken: jwt("7"), refreshToken: "fixture-refresh-7", orgId: 7 });
    await tldwClient.initialize();
    getQueryClient().setQueryData(key, "alice");
    await tldwAuth.logout();
    const after = getQueryClient();
    expect(after.getQueryData(key)).toBeUndefined();
    const generation = getQueryAccountGeneration();
    await tldwClient.updateConfig({ accessToken: jwt("8"), refreshToken: "fixture-refresh-8", orgId: 8 });
    expect(getQueryClient()).toBe(after);
    expect(getQueryAccountGeneration()).toBe(generation);
  });

  it("replaces the query client when another account signs in over a session", async () => {
    mocks.storage.set("tldwConfig", sessionConfig);
    const before = getQueryClient();
    before.setQueryData(key, "alice");
    await new TldwApiClient().updateConfig({ accessToken: jwt("8") });
    expect(getQueryClient()).not.toBe(before);
    expect(before.getQueryData(key)).toBeUndefined();
  });

  it("replaces the query client when another account signs in after the session was invalidated", async () => {
    const storedA = { ...target, accessToken: jwt("7"), refreshToken: "fixture-refresh-7", orgId: 7 };
    mocks.storage.set("tldwConfig", storedA);
    await tldwClient.initialize();
    const before = getQueryClient();
    before.setQueryData(key, "alice");
    expect(await tldwClient.invalidateRefreshSession(storedA)).toBe(true);
    await tldwClient.updateConfig({ accessToken: jwt("8"), refreshToken: "fixture-refresh-8", orgId: 8 });
    expect(getQueryClient()).not.toBe(before);
    expect(before.getQueryData(key)).toBeUndefined();
  });
});

it("discards inactive protected queries when ordinary sign-out finishes", async () => {
  mocks.storage.set("tldwConfig", sessionConfig);
  await tldwClient.initialize();
  const previous = getQueryClient();
  const key = ["integrations", "personal", "overview"];
  previous.setQueryData(key, { label: "Fixture overview" });
  await tldwAuth.logout();
  expect(previous.getQueryData(key)).toBeUndefined();
  expect(getQueryClient().getQueryData(key)).toBeUndefined();
});

it.each([
  { serverUrl: "https://other.example.test", authMode: "multi-user" as const },
  { serverUrl: target.serverUrl, authMode: "single-user" as const },
])("saves a changed connection without inheriting its previous session", async (destination) => {
  mocks.storage.set("tldwConfig", sessionConfig);
  const client = new TldwApiClient();
  await client.updateConfig(destination, () => {}, () => {});

  const saved = await client.getConfig();
  expect(saved).toMatchObject(destination);
  const hasSession = (config: TldwConfig) => Boolean(config.accessToken || config.refreshToken || config.apiBearer || config.orgId);
  expect(hasSession(saved!)).toBe(false);
  const destinationWrites = mocks.set.mock.calls.filter(([key, config]) =>
    key === "tldwConfig" && config.serverUrl === destination.serverUrl && config.authMode === destination.authMode);
  expect(destinationWrites.length).toBeGreaterThan(0);
  expect(destinationWrites.every(([, config]) => !hasSession(config))).toBe(true);
});

it("preserves the session on an equivalent server and accepts credentials from the new login", async () => {
  mocks.storage.set("tldwConfig", sessionConfig);
  const client = new TldwApiClient();
  await client.updateConfig({ serverUrl: "https://auth.example.test:443/base/" });
  expect((await client.getConfig())?.refreshToken === sessionConfig.refreshToken).toBe(true);

  await client.updateConfig({ serverUrl: "https://other.example.test", authMode: "multi-user" });
  await client.updateConfig({ accessToken: "new-fixture-access", refreshToken: "new-fixture-refresh", orgId: 8 });
  const current = await client.getConfig();
  expect(current?.orgId).toBe(8);
  expect(current?.refreshToken === "new-fixture-refresh").toBe(true);
});

it("discards a pending refresh when the user switches away and returns before signing in again", async () => {
  mocks.storage.set("tldwConfig", sessionConfig);
  const client = new TldwApiClient();
  let release!: () => void;
  const held = new Promise<void>(resolve => { release = resolve; });
  const refresh = held.then(() => client.commitTokenRefresh(sessionConfig, sessionConfig.refreshToken!, {
    accessToken: "rotated-fixture-access", refreshToken: "rotated-fixture-refresh",
  }));

  await client.updateConfig({ serverUrl: "https://other.example.test" });
  await client.updateConfig(target);
  release();
  expect(await refresh).toBe(false);
  const current = await client.getConfig();
  expect(Boolean(current?.accessToken || current?.refreshToken)).toBe(false);
});

it.each(["target", "ABA"])(
  "rejects token publication after an awaited client read changes %s",
  async (change) => {
    const client = new TldwApiClient();
    vi.spyOn(client, "initialize").mockResolvedValue(undefined);
    let invalidated = false;
    vi.spyOn(client, "getConfig").mockImplementation(async () => {
      await Promise.resolve();
      invalidated = true;
      return change === "target"
        ? { ...target, serverUrl: "https://other.example.test" }
        : target;
    });
    await expect(
      client.updateConfig({ accessToken: "new-private-token" }, (current) => {
        if (invalidated || current.serverUrl !== target.serverUrl)
          throw createServicePromptScopeChangedError();
      }),
    ).rejects.toMatchObject({ status: 412 });
    expect(mocks.set).not.toHaveBeenCalled();
    expect(mocks.storage.get("tldwConfig")).toEqual(target);
  },
);
it("allows a current same-target guarded credential commit", async () => {
  const client = new TldwApiClient();
  vi.spyOn(client, "initialize").mockResolvedValue(undefined);
  vi.spyOn(client, "getConfig").mockResolvedValue(target);
  await client.updateConfig({ accessToken: "new-private-token" }, (current) => {
    expect(current.serverUrl).toBe(target.serverUrl);
  });
  expect(mocks.storage.get("tldwConfig")).toMatchObject({
    ...target,
    accessToken: "new-private-token",
  });
});

it("does not publish Alice after Bob replaces config during storage resolution", async () => {
  const client = new TldwApiClient();
  // The config cache and its storage handles live on the client's config service (ADR-308).
  const internal = client.configService as unknown as {
    storage: { set: (key: string, value: unknown) => Promise<void> };
    config: unknown;
  };
  // Model initialize's eventual reload, so a later repair cannot hide an earlier
  // stale public config event. Neither this probe nor the fixture makes network I/O.
  vi.spyOn(client, "initialize").mockImplementation(async () => {
    internal.config = mocks.storage.get("tldwConfig");
  });
  vi.spyOn(client, "getConfig").mockImplementation(
    async () =>
      mocks.storage.get("tldwConfig") as import("../TldwApiClient").TldwConfig,
  );
  const originalSet = internal.storage.set.bind(internal.storage);
  let release!: () => void;
  let entered!: () => void;
  const began = new Promise<void>((resolve) => {
    entered = resolve;
  });
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  let first = true;
  vi.spyOn(internal.storage, "set").mockImplementation(async (key, value) => {
    await originalSet(key, value);
    if (first) {
      first = false;
      entered();
      await held;
    }
  });
  let invalidated = false;
  const pending = client.updateConfig(
    { accessToken: "alice-new-token" },
    () => {
      if (invalidated) throw createServicePromptScopeChangedError();
    },
  );
  await began;
  const bob = {
    ...target,
    serverUrl: "https://auth.example.test/other",
    accessToken: "bob-token",
  };
  await client.updateConfig(bob);
  invalidated = true;
  const published: unknown[] = [];
  const listener = () => {
    published.push(internal.config);
  };
  window.addEventListener("tldw:config-updated", listener);
  try {
    release();
    await pending.catch(() => undefined);
    expect(mocks.storage.get("tldwConfig")).toEqual(bob);
    expect(internal.config).toEqual(bob);
    expect(published).not.toContainEqual({
      ...target,
      accessToken: "alice-new-token",
    });
  } finally {
    window.removeEventListener("tldw:config-updated", listener);
  }
});

it("review: rejects stale cached sign-in before transmitting credentials", async () => {
  const { tldwClient } = await import("../TldwApiClient");
  const { TldwAuthService } = await import("../TldwAuth");
  const { bgRequest } = await import("@/services/background-proxy");
  (tldwClient.configService as unknown as { config: unknown }).config = target;
  mocks.storage.set("tldwConfig", {
    ...target,
    serverUrl: "https://auth.example.test/other",
  });
  vi.mocked(bgRequest).mockClear();
  vi.mocked(bgRequest).mockResolvedValue({
    access_token: "late-token",
    token_type: "bearer",
  });
  await new TldwAuthService()
    .login({ username: "alice", password: "synthetic" }, { target })
    .catch(() => undefined);
  expect(bgRequest).not.toHaveBeenCalled();
});

it("accepts its own successful storage account event without cancelling login", async () => {
  const { tldwClient } = await import("../TldwApiClient");
  const { TldwAuthService } = await import("../TldwAuth");
  const { bgRequest } = await import("@/services/background-proxy");
  (tldwClient.configService as unknown as { config: unknown }).config = null;
  vi.mocked(bgRequest).mockResolvedValue({
    access_token: "own-new-token",
    token_type: "bearer",
  });
  mocks.set.mockImplementationOnce((key, value) =>
    window.dispatchEvent(
      new StorageEvent("storage", {
        key,
        oldValue: JSON.stringify(target),
        newValue: JSON.stringify(value),
      }),
    ),
  );
  await expect(
    new TldwAuthService().login(
      { username: "alice", password: "synthetic" },
      { target },
    ),
  ).resolves.toMatchObject({ access_token: "own-new-token" });
  expect(await tldwClient.getConfig()).toMatchObject({
    ...target,
    accessToken: "own-new-token",
  });
});

it("does not publish login after its view unmounts during the storage write", async () => {
  const { tldwClient } = await import("../TldwApiClient");
  const { TldwAuthService } = await import("../TldwAuth");
  const { bgRequest } = await import("@/services/background-proxy");
  (tldwClient.configService as unknown as { config: unknown }).config = null;
  vi.mocked(bgRequest).mockResolvedValue({
    access_token: "own-new-token",
    token_type: "bearer",
  });
  const controller = new AbortController();
  mocks.set.mockImplementationOnce(() => controller.abort());
  const published = vi.fn();
  window.addEventListener("tldw:config-updated", published);
  try {
    await expect(
      new TldwAuthService().login(
        { username: "alice", password: "synthetic" },
        { target, signal: controller.signal },
      ),
    ).rejects.toMatchObject({ status: 412 });
    expect(published).not.toHaveBeenCalled();
  } finally {
    window.removeEventListener("tldw:config-updated", published);
  }
});

it("adopts a same-principal token refresh that finishes before the login write promise resolves", async () => {
  const client = new TldwApiClient();
  const jwt = (nonce: number) =>
    `header.${btoa(JSON.stringify({ sub: "42", nonce }))}.signature`;
  const written = { ...target, accessToken: jwt(1) };
  const refreshed = { ...target, accessToken: jwt(2) };
  const internal = client.configService as unknown as {
    storage: { set: (key: string, value: unknown) => Promise<void> };
    config: unknown;
  };
  vi.spyOn(client, "initialize").mockImplementation(async () => {
    internal.config = mocks.storage.get("tldwConfig");
  });
  vi.spyOn(client, "getConfig").mockImplementation(
    async () =>
      mocks.storage.get("tldwConfig") as import("../TldwApiClient").TldwConfig,
  );
  vi.spyOn(internal.storage, "set").mockImplementation(async (key, _value) => {
    mocks.storage.set(key, refreshed);
  });
  const published: unknown[] = [];
  const listener = () => {
    published.push(internal.config);
  };
  window.addEventListener("tldw:config-updated", listener);
  try {
    await client.updateConfig(written, () => {});
    expect(internal.config).toEqual(refreshed);
    expect(published).not.toContainEqual(written);
  } finally {
    window.removeEventListener("tldw:config-updated", listener);
  }
});

it("does not publish an obsolete storage-read snapshot after Bob commits", async () => {
  const client = new TldwApiClient();
  const internal = client.configService as unknown as {
    storage: {
      get: (key: string) => Promise<unknown>;
      set: (key: string, value: unknown) => Promise<void>;
    };
    config: unknown;
  };
  vi.spyOn(client, "initialize").mockImplementation(async () => {
    internal.config = mocks.storage.get("tldwConfig");
  });
  vi.spyOn(client, "getConfig").mockImplementation(
    async () =>
      mocks.storage.get("tldwConfig") as import("../TldwApiClient").TldwConfig,
  );
  let release!: () => void;
  let entered!: () => void;
  const began = new Promise<void>((resolve) => {
    entered = resolve;
  });
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  const originalGet = internal.storage.get.bind(internal.storage);
  let first = true;
  vi.spyOn(internal.storage, "get").mockImplementation(async (key) => {
    const value = await originalGet(key);
    // Hold the verification read: the first read after the write.
    if (first && mocks.set.mock.calls.length) {
      first = false;
      entered();
      await held;
    }
    return value;
  });
  let invalidated = false;
  const pending = client.updateConfig(
    { accessToken: "alice-new-token" },
    () => {
      if (invalidated) throw createServicePromptScopeChangedError();
    },
  );
  await began;
  const bob = {
    ...target,
    serverUrl: "https://auth.example.test/other",
    accessToken: "bob-token",
  };
  await client.updateConfig(bob);
  invalidated = true;
  const published: unknown[] = [];
  const listener = () => {
    published.push(internal.config);
  };
  window.addEventListener("tldw:config-updated", listener);
  try {
    release();
    await pending.catch(() => undefined);
    expect(mocks.storage.get("tldwConfig")).toEqual(bob);
    expect(internal.config).toEqual(bob);
    expect(published).not.toContainEqual({
      ...target,
      accessToken: "alice-new-token",
    });
  } finally {
    window.removeEventListener("tldw:config-updated", listener);
  }
});

it.each(["own", "refresh", "foreign", "ABA"] as const)(
  "handles a %s storage event during the guarded verification read",
  async (change) => {
    const client = new TldwApiClient();
    const jwt = (sub: string, nonce: number) =>
      `header.${btoa(JSON.stringify({ sub, nonce }))}.signature`;
    const alice = { ...target, accessToken: jwt("2", 1) };
    const refreshed = { ...target, accessToken: jwt("2", 2) };
    const bob = { ...target, accessToken: jwt("3", 1) };
    const internal = client.configService as unknown as {
      storage: { get: (key: string) => Promise<unknown> };
      config: unknown;
    };
    vi.spyOn(client, "initialize").mockImplementation(async () => {
      internal.config = mocks.storage.get("tldwConfig");
    });
    vi.spyOn(client, "getConfig").mockResolvedValue(target);
    let release!: () => void;
    let entered!: () => void;
    const began = new Promise<void>((resolve) => {
      entered = resolve;
    });
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    const originalGet = internal.storage.get.bind(internal.storage);
    vi.spyOn(internal.storage, "get").mockImplementation(async (key) => {
      const snapshot = await originalGet(key);
      // Hold the verification read: the first read after the write.
      if (!mocks.set.mock.calls.length) return snapshot;
      entered();
      await held;
      return snapshot;
    });
    const pending = client.updateConfig(alice, () => {});
    // Attach rejection handling before releasing the read.
    const settled = pending.then(
      () => "accepted",
      (error) => error.status,
    );
    await began;
    const observed =
      change === "refresh" ? refreshed : change === "own" ? alice : bob;
    const emit = (previous: unknown, current: unknown) => {
      mocks.storage.set("tldwConfig", current);
      window.dispatchEvent(
        new StorageEvent("storage", {
          key: "tldwConfig",
          oldValue: JSON.stringify(previous),
          newValue: JSON.stringify(current),
        }),
      );
    };
    emit(change === "own" ? target : alice, observed);
    if (change === "ABA") emit(bob, alice);
    const published = vi.fn();
    window.addEventListener("tldw:config-updated", published);
    try {
      release();
      if (change === "foreign" || change === "ABA") {
        expect(await settled).toBe(412);
        expect(published).not.toHaveBeenCalled();
      } else {
        expect(await settled).toBe("accepted");
        expect(internal.config).toEqual(observed);
      }
      expect(mocks.storage.get("tldwConfig")).toEqual(
        change === "ABA" ? alice : observed,
      );
    } finally {
      window.removeEventListener("tldw:config-updated", published);
    }
  },
);

it("review: rejects an account ABA while the completed storage write promise is delayed", async () => {
  const { tldwClient } = await import("../TldwApiClient");
  const { TldwAuthService } = await import("../TldwAuth");
  const { bgRequest } = await import("@/services/background-proxy");
  const jwt = (sub: string) =>
    `header.${btoa(JSON.stringify({ sub }))}.signature`;
  (tldwClient.configService as unknown as { config: unknown }).config = null;
  vi.mocked(bgRequest).mockResolvedValue({
    access_token: jwt("alice"),
    token_type: "bearer",
  });
  const internal = tldwClient.configService as unknown as {
    storage: { set: (key: string, value: unknown) => Promise<void> };
  };
  const originalSet = internal.storage.set.bind(internal.storage);
  let release!: () => void;
  let entered!: () => void;
  const began = new Promise<void>((resolve) => {
    entered = resolve;
  });
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  vi.spyOn(internal.storage, "set").mockImplementationOnce(
    async (key, value) => {
      await originalSet(key, value);
      entered();
      await held;
    },
  );
  const pending = new TldwAuthService().login(
    { username: "alice", password: "synthetic" },
    { target },
  );
  const settled = pending.then(
    () => "accepted",
    (error) => error.status,
  );
  await began;
  const alice = mocks.storage.get("tldwConfig");
  const bob = { ...target, accessToken: jwt("bob") };
  for (const [previous, current] of [
    [alice, bob],
    [bob, alice],
  ]) {
    mocks.storage.set("tldwConfig", current);
    window.dispatchEvent(
      new StorageEvent("storage", {
        key: "tldwConfig",
        oldValue: JSON.stringify(previous),
        newValue: JSON.stringify(current),
      }),
    );
  }
  release();
  expect(await settled).toBe(412);
});

it("review: keeps a newer verified storage value over a delayed own event", async () => {
  const client = new TldwApiClient();
  const jwt = (nonce: number) =>
    `header.${btoa(JSON.stringify({ sub: "42", nonce }))}.signature`;
  const alice = { ...target, accessToken: jwt(1) };
  const refreshed = { ...target, accessToken: jwt(2) };
  const internal = client.configService as unknown as {
    storage: { get: (key: string) => Promise<unknown> };
    config: unknown;
  };
  vi.spyOn(client, "initialize").mockResolvedValue(undefined);
  vi.spyOn(client, "getConfig").mockResolvedValue(target);
  const originalGet = internal.storage.get.bind(internal.storage);
  let verified = false;
  vi.spyOn(internal.storage, "get").mockImplementation(async (key) => {
    // Model the verification read: the first read after the write.
    if (verified || !mocks.set.mock.calls.length) return await originalGet(key);
    verified = true;
    // The verification read captures refresh2; an older own-write event arrives
    // while the storage API is resolving that read.
    mocks.storage.set("tldwConfig", refreshed);
    const snapshot = refreshed;
    window.dispatchEvent(
      new StorageEvent("storage", {
        key: "tldwConfig",
        oldValue: JSON.stringify(target),
        newValue: JSON.stringify(alice),
      }),
    );
    return snapshot;
  });
  await client.updateConfig(alice, () => {});
  expect(internal.config).toEqual(refreshed);
});

it("review: rejects a verified foreign account despite a delayed own storage event", async () => {
  const client = new TldwApiClient();
  const jwt = (sub: string) =>
    `header.${btoa(JSON.stringify({ sub }))}.signature`;
  const alice = { ...target, accessToken: jwt("alice") };
  const bob = { ...target, accessToken: jwt("bob") };
  const internal = client.configService as unknown as {
    storage: { get: (key: string) => Promise<unknown> };
    config: unknown;
  };
  const initSpy = vi.spyOn(client, "initialize").mockResolvedValue(undefined);
  const configSpy = vi.spyOn(client, "getConfig").mockResolvedValue(target);
  const originalGet = internal.storage.get.bind(internal.storage);
  let verified = false;
  vi.spyOn(internal.storage, "get").mockImplementation(async (key) => {
    // Model the verification read: the first read after the write.
    if (verified || !mocks.set.mock.calls.length) return await originalGet(key);
    verified = true;
    // Bob has committed before this read captures its result. The notification
    // still queued from our older Alice write is delivered during that read.
    mocks.storage.set("tldwConfig", bob);
    window.dispatchEvent(
      new StorageEvent("storage", {
        key: "tldwConfig",
        oldValue: JSON.stringify(target),
        newValue: JSON.stringify(alice),
      }),
    );
    return bob;
  });
  const outcome = await client
    .updateConfig(alice, () => {})
    .then(
      () => "accepted",
      (error) => error.status,
    );
  initSpy.mockRestore();
  configSpy.mockRestore();
  const visible = await client.getConfig();
  expect({ outcome, visible, stored: mocks.storage.get("tldwConfig") }).toEqual(
    { outcome: 412, visible: bob, stored: bob },
  );
});

const actorToken = (user: string, revision = 1) =>
  `test.${btoa(JSON.stringify({ sub: user, revision }))}.signature`;

it.each([
  ["logout", undefined, null],
  ["another principal", actorToken("bob"), null],
  ["same-principal rotation", actorToken("alice", 2), "alice-reference"],
] as const)(
  "A01: a cold settings client handles its automatic Chat handoff on %s",
  async (_kind, accessToken, expectedReference) => {
    const alice = { ...target, accessToken: actorToken("alice") };
    mocks.storage.set("tldwConfig", alice);
    sessionStorage.setItem("tldw-h1-playground-reference", "alice-reference");
    sessionStorage.setItem("unrelated-view-reference", "keep-unrelated");
    const publishedReferences: Array<string | null> = [];
    const onBoundary = (event: Event) => {
      if (
        (event as CustomEvent<{ authorityChanged: boolean }>).detail
          .authorityChanged
      )
        publishedReferences.push(
          sessionStorage.getItem("tldw-h1-playground-reference"),
        );
    };
    window.addEventListener("tldw:config-updated", onBoundary);
    try {
      const client = new TldwApiClient();
      vi.spyOn(client, "initialize").mockResolvedValue(undefined);
      vi.spyOn(client, "getConfig").mockImplementation(
        async () => mocks.storage.get("tldwConfig") as TldwConfig,
      );
      await client.updateConfig({ accessToken });
      expect(sessionStorage.getItem("tldw-h1-playground-reference")).toBe(
        expectedReference,
      );
      expect(sessionStorage.getItem("unrelated-view-reference")).toBe(
        "keep-unrelated",
      );
      expect(publishedReferences).toEqual(
        expectedReference === null ? [null] : [],
      );
    } finally {
      window.removeEventListener("tldw:config-updated", onBoundary);
      sessionStorage.clear();
    }
  },
);

it("A01: blocked automatic-handoff storage cannot interrupt a committed account change", async () => {
  mocks.storage.set("tldwConfig", {
    ...target,
    accessToken: actorToken("alice"),
  });
  const client = new TldwApiClient();
  vi.spyOn(client, "initialize").mockResolvedValue(undefined);
  vi.spyOn(client, "getConfig").mockImplementation(
    async () => mocks.storage.get("tldwConfig") as TldwConfig,
  );
  vi.spyOn(Storage.prototype, "removeItem").mockImplementation(() => {
    throw new DOMException("Storage unavailable", "SecurityError");
  });
  await client.updateConfig({ accessToken: actorToken("bob") });
  expect(mocks.storage.get("tldwConfig")).toMatchObject({
    ...target,
    accessToken: actorToken("bob"),
  });
});
