"""Pytest configuration for embodied-ai-architect tests."""

import os

import pytest


def pytest_addoption(parser):
    """Add custom pytest options."""
    parser.addoption(
        "--live-api",
        action="store_true",
        default=False,
        help="Run tests against live Anthropic API (requires ANTHROPIC_API_KEY)",
    )


@pytest.fixture
def live_api(request):
    """Check if live API testing is enabled."""
    return request.config.getoption("--live-api")


def pytest_collection_modifyitems(config, items):
    """Skip ``requires_api`` tests unless --live-api is given and a key is set.

    Live tests spend real money, so a key in the environment alone must not run them.
    """
    if not config.getoption("--live-api"):
        reason = "live API test: pass --live-api to run"
    elif not os.environ.get("ANTHROPIC_API_KEY"):
        reason = "live API test: ANTHROPIC_API_KEY not set"
    else:
        return
    skip = pytest.mark.skip(reason=reason)
    for item in items:
        if "requires_api" in item.keywords:
            item.add_marker(skip)
