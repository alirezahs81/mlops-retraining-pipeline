"""Security regression tests for API browser-origin policy."""

from src.serving.api import app


def test_cors_does_not_allow_wildcard_origins():
    cors_middleware = next(
        middleware
        for middleware in app.user_middleware
        if middleware.cls.__name__ == "CORSMiddleware"
    )

    assert "*" not in cors_middleware.options["allow_origins"]
    assert cors_middleware.options["allow_credentials"] is True
    assert cors_middleware.options["allow_methods"] == ["GET", "POST", "OPTIONS"]
