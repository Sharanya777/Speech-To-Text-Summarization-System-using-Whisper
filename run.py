#!/usr/bin/env python
"""Convenience script to run the FastAPI server."""

import uvicorn

from app.core.config import get_settings


def main():
    """Run the application server."""
    settings = get_settings()

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )


if __name__ == "__main__":
    main()
