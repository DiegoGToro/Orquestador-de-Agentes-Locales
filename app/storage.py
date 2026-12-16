from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from app.models import AppSettings, Project, utc_now_iso

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROJECTS_FILE = DATA_DIR / "projects.json"
SETTINGS_FILE = DATA_DIR / "settings.json"

load_dotenv(BASE_DIR / ".env")


class Storage:
    def __init__(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --- Settings ---

    def load_settings(self) -> AppSettings:
        env_key = os.getenv("GEMINI_API_KEY", "").strip()
        env_model = os.getenv("GEMINI_DEFAULT_MODEL", "gemini-4-hydrogen").strip()
        env_ollama = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()

        if SETTINGS_FILE.exists():
            try:
                raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                settings = AppSettings.model_validate(raw)
                if not settings.gemini_api_key and env_key:
                    settings.gemini_api_key = env_key
                return settings
            except Exception:
                pass

        return AppSettings(
            gemini_api_key=env_key,
            gemini_default_model=env_model or "gemini-4-hydrogen",
            ollama_base_url=env_ollama or "http://127.0.0.1:11434",
        )

    def save_settings(self, settings: AppSettings) -> AppSettings:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(
            settings.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return settings

    # --- Projects ---

    def list_projects(self) -> list[Project]:
        if not PROJECTS_FILE.exists():
            return []
        try:
            raw = json.loads(PROJECTS_FILE.read_text(encoding="utf-8"))
            return [Project.model_validate(item) for item in raw]
        except Exception:
            return []

    def _write_projects(self, projects: list[Project]) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        payload = [p.model_dump(mode="json") for p in projects]
        PROJECTS_FILE.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def get_project(self, project_id: str) -> Optional[Project]:
        for proj in self.list_projects():
            if proj.id == project_id:
                return proj
        return None

    def save_project(self, project: Project) -> Project:
        project.updated_at = utc_now_iso()
        projects = self.list_projects()
        updated = False
        for i, existing in enumerate(projects):
            if existing.id == project.id:
                projects[i] = project
                updated = True
                break
        if not updated:
            projects.insert(0, project)
        self._write_projects(projects)
        return project

    def delete_project(self, project_id: str) -> bool:
        projects = self.list_projects()
        filtered = [p for p in projects if p.id != project_id]
        if len(filtered) == len(projects):
            return False
        self._write_projects(filtered)
        return True
