
"""Start the configured HTTP application with python -m src.main."""

import uvicorn

from src.services.application_settings import ApplicationSettings


def main() -> None:
    application = ApplicationSettings.load().app.get("application", {})
    uvicorn.run(
        "src.api.app:app",
        host=application.get("host", "127.0.0.1"),
        port=application.get("port", 8000),
    )


if __name__ == "__main__":
    main()
