import argparse
import sys

import uvicorn

from core.errors import ConfigError

from app import config, startup
from app.main import load_env


CLOSE_CONNECTIONS_SEC = 6
LARGEST_MESSAGE_BYTES = 256 * 1024
CANNOT_START = 2


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app")
    parser.add_argument(
        "--check", action="store_true", help="say what is missing to start, then exit"
    )
    only_check = parser.parse_args().check

    load_env()
    try:
        server_config = config.load_config()
    except (ConfigError, ValueError) as e:
        sys.exit(_cannot_start(f"The configuration is not usable: {e}"))

    found = startup.missing(server_config)
    if found:
        startup.report(server_config.pipeline_name, found)
    if stops := startup.stops(found):
        sys.exit(_cannot_start(f"Not started: {stops} problem(s) marked STOP above."))
    if only_check:
        print(f"{server_config.pipeline_name} can start.")
        return

    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=server_config.server.host,
        port=server_config.server.port,
        log_config=None,
        timeout_graceful_shutdown=CLOSE_CONNECTIONS_SEC,
        ws_max_size=LARGEST_MESSAGE_BYTES,
    )


def _cannot_start(why: str) -> int:
    print(why, file=sys.stderr)
    return CANNOT_START


if __name__ == "__main__":
    main()
