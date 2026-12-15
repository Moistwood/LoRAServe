"""Entry point: ``python -m engine.server`` starts the platform API.

The engine runs in-process on a dedicated thread, so run uvicorn with exactly
one worker process (the default when passing an app object).
"""

from __future__ import annotations

import uvicorn

from engine.server.api import create_app
from engine.server.config import ServerSettings


def main() -> int:
    settings = ServerSettings()
    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
