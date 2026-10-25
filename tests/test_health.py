"""Tests for application health and documentation endpoints."""

from collections.abc import Generator

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> Generator[TestClient]:
    """Test client fixture scoped per module."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint_status_code(client: TestClient) -> None:
    """Verify the health endpoint returns HTTP 200 OK."""
    response = client.get("/health")
    assert response.status_code == status.HTTP_200_OK


def test_health_endpoint_status_field(client: TestClient) -> None:
    """Verify the health endpoint response contains expected status field and metadata."""
    response = client.get("/health")
    data = response.json()
    assert "status" in data
    assert data["status"] == "ok"
    assert "version" in data
    assert "environment" in data


def test_docs_endpoint_accessible(client: TestClient) -> None:
    """Verify interactive API documentation is exposed at /docs."""
    response = client.get("/docs")
    assert response.status_code == status.HTTP_200_OK
    assert "text/html" in response.headers.get("content-type", "")


def test_openapi_json_accessible(client: TestClient) -> None:
    """Verify OpenAPI specification JSON endpoint is reachable and accurate."""
    response = client.get("/openapi.json")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert "/health" in data["paths"]
    assert "openapi" in data
