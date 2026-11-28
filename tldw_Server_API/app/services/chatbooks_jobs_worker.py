"""Standalone owner for the Chatbooks WorkerSDK poller."""

import asyncio

from tldw_Server_API.app.core.Chatbooks.services.jobs_worker import main as poll_chatbooks
from tldw_Server_API.app.services.standalone_profile_runtime import standalone_profile_runtime


async def main() -> None:
    async with standalone_profile_runtime():
        await poll_chatbooks()


if __name__ == "__main__":
    asyncio.run(main())
