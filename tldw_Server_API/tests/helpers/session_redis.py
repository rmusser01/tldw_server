"""Small Redis double for session cache tests."""

from collections import defaultdict


class Pipeline:
    """Run queued commands together and record the keys they touched."""

    def __init__(self, client):
        self.client = client
        self.commands = []

    def __getattr__(self, name):
        def queue(*args, **kwargs):
            self.commands.append((name, args, kwargs))
            return self

        return queue

    async def execute(self):
        results = []
        for name, args, kwargs in self.commands:
            self.client.calls.append((name, args[0]))
            results.append(await getattr(self.client, name)(*args, **kwargs))
        return results


class FakeRedis:
    """Store session metadata and model the sorted set operations used by the manager."""

    def __init__(self):
        self.calls = []
        self.ttls = {}
        self.scores = defaultdict(dict)
        self.kv: dict[str, str] = {}
        self.sets: defaultdict[str, set[int]] = defaultdict(set)

    async def setex(self, key, ttl, value):
        self.kv[key] = value

    async def sadd(self, key, value):
        self.sets[key].add(value)

    async def expire(self, key, ttl, *, nx=False, gt=False):
        if nx:
            self.ttls.setdefault(key, ttl)
        if gt and key in self.ttls:
            self.ttls[key] = max(ttl, self.ttls[key])

    async def zadd(self, key, mapping, *, gt=False):
        for member, score in mapping.items():
            if not gt or self.scores[key].get(member, 0) < score:
                self.scores[key][member] = score

    async def zremrangebyscore(self, key, low, high):
        for member, score in list(self.scores[key].items()):
            if float(low) <= score <= float(high):
                del self.scores[key][member]

    async def zrange(self, key, start, stop):
        return list(self.scores[key])[start : stop + 1 if stop != -1 else None]

    async def zrem(self, key, member):
        self.scores[key].pop(member, None)

    def pipeline(self, transaction=True):
        return Pipeline(self)


    async def get(self, key):
        self.calls.append(("get", key))
        return self.kv.get(key)

    async def exists(self, key):
        return 1 if key in self.kv else 0

    async def delete(self, *keys):
        for key in keys:
            self.calls.append(("delete", key))
            self.kv.pop(key, None)
            self.sets.pop(key, None)
            self.scores.pop(key, None)
            self.ttls.pop(key, None)

    async def scan_iter(self, pattern):
        self.calls.append(("scan", pattern))
        if pattern != "session:*":
            return
        # Iterate over a snapshot to allow mutation during iteration
        for key in list(self.kv.keys()):
            if key.startswith("session:"):
                yield key
