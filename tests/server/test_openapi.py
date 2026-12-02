"""OpenAPI schema of the public endpoints used by Sola MPD (no database needed)."""

from __future__ import annotations

from pydantic import SecretStr

from lainbow.core import models
from lainbow.core.settings import ServerSettings
from lainbow.server.app import create_app


def make_settings(*model_names: str) -> ServerSettings:
    return ServerSettings(
        database_url=SecretStr("postgresql://unused/x"),
        models=list(model_names),
        scan_interval_min=0,
    )


def test_openapi_stats_schema() -> None:
    app = create_app(make_settings("muq", "mert"))
    schema = app.openapi()
    ref = schema["paths"]["/api/v1/stats"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]["$ref"]
    component_name = ref.rsplit("/", 1)[-1]
    assert component_name == "StatsOut"
    props = schema["components"]["schemas"][component_name]["properties"]
    expected = {
        "total_songs",
        "pending_tasks",
        "running_tasks",
        "analysis",
        *(f"songs_with_{model_id}" for model_id in models.MODELS),
    }
    assert expected <= set(props)
    assert props["pending_tasks"].get("description")


def test_openapi_song_analysis_schema() -> None:
    app = create_app(make_settings("muq"))
    schema = app.openapi()
    ref = schema["paths"]["/api/v1/songs/{file_path}/analysis"]["get"]["responses"]["200"][
        "content"
    ]["application/json"]["schema"]["$ref"]
    assert ref.endswith("/SongAnalysisOut")
    task_props = schema["components"]["schemas"]["TaskAnalysisOut"]["properties"]
    assert set(task_props["state"]["enum"]) == {"pending", "leased", "done", "failed"}
