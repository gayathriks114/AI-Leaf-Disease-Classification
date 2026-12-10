"""Root WSGI/ASGI-style entrypoint for Render and Gunicorn (`gunicorn app:app`)."""

from __future__ import annotations

from backend.app import application, handler, make_app, serve, wsgi_app

app = wsgi_app

__all__ = ["app", "application", "handler", "wsgi_app", "make_app", "serve"]


if __name__ == "__main__":
    import os

    serve(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
    )
