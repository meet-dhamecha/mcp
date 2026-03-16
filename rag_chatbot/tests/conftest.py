"""
Shared pytest fixtures and configuration.
"""
import pytest


# Force asyncio mode for all async tests
@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"
