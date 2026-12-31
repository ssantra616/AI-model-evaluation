"""HTTP client connecting the Streamlit dashboard to the Verity AI FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import requests

DEFAULT_API_URL = os.getenv("VERITY_API_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiClientError(RuntimeError):
    """User-friendly API error raised on connection, auth, or validation issues."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class VerityApiClient:
    """Thin, stateless client for the Verity AI REST API."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_URL,
        token: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = requests.request(
                method,
                url,
                headers=self._headers(),
                json=json_body,
                params=params,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise ApiClientError(
                f"Unable to reach Verity AI API at {self.base_url}. "
                "Verify the FastAPI server is running."
            ) from exc

        if response.status_code >= 400:
            message = f"API request failed (HTTP {response.status_code})."
            try:
                body = response.json()
                if isinstance(body, dict) and isinstance(body.get("error"), dict):
                    message = str(body["error"].get("message", message))
                elif isinstance(body, dict) and "detail" in body:
                    message = str(body["detail"])
            except ValueError:
                pass
            raise ApiClientError(message, status_code=response.status_code)

        try:
            return response.json()
        except ValueError as exc:
            raise ApiClientError("API returned an invalid JSON response.") from exc

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def login(self, username: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/auth/token",
            json_body={"username": username, "password": password},
        )

    def me(self) -> dict[str, Any]:
        return self._request("GET", "/auth/me")

    def list_models(self) -> dict[str, Any]:
        return self._request("GET", "/models")

    def list_datasets(self) -> list[str]:
        data = self._request("GET", "/datasets")
        return list(data.get("datasets", []))

    def run_evaluation(
        self,
        *,
        dataset_filename: str,
        model_name: str,
        model_version: str,
        categories: list[str] | None,
        include_llm_judge: bool,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/evaluations/run",
            json_body={
                "dataset_filename": dataset_filename,
                "model_name": model_name,
                "model_version": model_version,
                "categories": categories,
                "include_llm_judge": include_llm_judge,
            },
        )

    def list_evaluations(self, model_name: str | None = None) -> list[dict[str, Any]]:
        params = {"model_name": model_name} if model_name else None
        return list(self._request("GET", "/evaluations", params=params).get("runs", []))

    def get_evaluation(self, run_id: str) -> dict[str, Any]:
        return self._request("GET", f"/evaluations/{run_id}")

    def list_risks(
        self,
        *,
        run_id: str | None = None,
        status: str | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        params = {k: v for k, v in {"run_id": run_id, "status": status, "category": category}.items() if v}
        return self._request("GET", "/risks", params=params or None)

    def update_risk(
        self,
        risk_id: str,
        *,
        status: str | None = None,
        severity: str | None = None,
        likelihood: str | None = None,
        assigned_owner: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"note": note}
        if status is not None:
            body["status"] = status
        if severity is not None:
            body["severity"] = severity
        if likelihood is not None:
            body["likelihood"] = likelihood
        if assigned_owner is not None:
            body["assigned_owner"] = assigned_owner
        return self._request("PATCH", f"/risks/{risk_id}", json_body=body)

    def get_governance_report(self, run_id: str) -> dict[str, Any]:
        return self._request("GET", f"/governance/report/{run_id}")

    def list_audit_logs(self, limit: int = 100) -> dict[str, Any]:
        return self._request("GET", "/audit-logs", params={"limit": limit})

    def verify_audit_chain(self) -> dict[str, Any]:
        return self._request("GET", "/audit-logs/verify")
