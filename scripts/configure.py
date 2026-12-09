"""
Ovme-Server-Qwen Configuration Module
Manages global settings, constants, and the open model catalog.
Serves Qwen 3.6/3.8 27B/35B OpenVINO models to OpenHands.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Type, TypeVar

# --- inline sys.path setup ---
_HERE = Path(__file__).parent.absolute()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
# -----------------------------

T = TypeVar("T")


def _from_dict(cls: Type[T], data: Dict[str, Any] | None) -> T:
    if not data:
        return cls()
    allowed = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    grpc_port: int = 8001
    log_level: str = "INFO"
    model_name: str = "Not Set"
    model_path: str = "models"
    max_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.9
    repeat_penalty: float = 1.1
    target_device: str = "CPU"
    tool_parser: str = "qwen3coder"
    reasoning_parser: str = "qwen3"
    cache_size_gb: int = 4
    load_timeout_sec: int = 420


@dataclass
class OpenHandsConfig:
    api_base: str = "http://127.0.0.1:8000/v1"
    api_key: str = "ovms-local-key"
    model_name: str = "Not Set"
    max_iterations: int = 50
    local_runtime: bool = True


@dataclass
class SystemConfig:
    python_version: str = "3.12"
    openvino_version: str = "2026.2.1"
    ovms_version: str = "2026.2.1"
    data_dir: str = "data"
    venv_dir: str = "venv"
    log_dir: str = "data/logs"
    cache_dir: str = "data/cache"
    ovms_exe_path: str = ""
    optimal_threads: int = 0  # <-- Moved from constants.ini


class ConfigManager:
    def __init__(self) -> None:
        self.script_dir = Path(__file__).parent.parent.absolute()
        self.data_dir = self.script_dir / "data"
        self.settings_file = self.data_dir / "settings.json"
        self.models_dir = self.script_dir / "models"

        self.data_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        self.settings = self.load_settings()

        self.server = _from_dict(ServerConfig, self.settings.get("server_config"))
        self.openhands = _from_dict(
            OpenHandsConfig, self.settings.get("openhands_integration")
        )
        self.system = _from_dict(SystemConfig, self.settings.get("system_config"))
        self._sync_settings_shape()

    def _sync_settings_shape(self) -> None:
        self.settings["server_config"] = asdict(self.server)
        self.settings["openhands_integration"] = asdict(self.openhands)
        self.settings["system_config"] = asdict(self.system)
        self.save_settings(self.settings)

    def load_settings(self) -> Dict[str, Any]:
        if self.settings_file.exists():
            with open(self.settings_file, "r", encoding="utf-8") as f:
                return json.load(f)
        default = {
            "server_config": asdict(ServerConfig()),
            "openhands_integration": asdict(OpenHandsConfig()),
            "system_config": asdict(SystemConfig()),
        }
        self.save_settings(default)
        return default

    def save_settings(self, settings: Dict[str, Any]) -> None:
        self.settings_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.settings_file, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)

    def update_server_config(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if hasattr(self.server, key):
                setattr(self.server, key, value)
        self.settings["server_config"] = asdict(self.server)
        self.save_settings(self.settings)

    def update_openhands_config(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if hasattr(self.openhands, key):
                setattr(self.openhands, key, value)
        self.settings["openhands_integration"] = asdict(self.openhands)
        self.save_settings(self.settings)

    def update_system_config(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if hasattr(self.system, key):
                setattr(self.system, key, value)
        self.settings["system_config"] = asdict(self.system)
        self.save_settings(self.settings)

    def is_model_path_set(self) -> bool:
        path = self.get_model_path()
        return path.exists() and self._has_ov_model_files(path)

    def _has_ov_model_files(self, path: Path) -> bool:
        if not path.exists() or not path.is_dir():
            return False
        xml_names = {f.stem for f in path.glob("*.xml")}
        bin_names = {f.stem for f in path.glob("*.bin")}
        return len(xml_names & bin_names) > 0

    def update_model_path(self, full_path: str) -> bool:
        path = Path(full_path)
        if not path.is_absolute():
            path = self.script_dir / path

        if not path.exists():
            print(f"   [X] Path does not exist: {path}")
            return False

        if not self._has_ov_model_files(path):
            print(f"   [X] No OpenVINO model files (.bin + .xml pair) found in: {path}")
            print("       Expected files like: openvino_model.bin/.xml or model.bin/.xml")
            return False

        folder_name = path.name
        self.server.model_path = str(path)
        self.server.model_name = folder_name
        self.openhands.model_name = folder_name
        self.openhands.api_base = f"http://{self.server.host}:{self.server.port}/v1"

        self.settings["server_config"] = asdict(self.server)
        self.settings["openhands_integration"] = asdict(self.openhands)
        self.save_settings(self.settings)
        print(f"   [OK] Model path updated to: {path}")
        print(f"   [OK] Model name set to: {self.server.model_name}")
        return True

    def scan_models_directory(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if not self.models_dir.exists():
            return results

        current = str(self.get_model_path())
        for root, _dirs, files in os.walk(self.models_dir):
            root_path = Path(root)
            xml_stems = {Path(f).stem for f in files if f.endswith(".xml")}
            bin_stems = {Path(f).stem for f in files if f.endswith(".bin")}
            common = xml_stems & bin_stems
            if not common:
                continue
            total_size = 0
            for f in files:
                if f.endswith(".bin") or f.endswith(".xml"):
                    total_size += (root_path / f).stat().st_size
            results.append(
                {
                    "name": root_path.name,
                    "full_path": str(root_path),
                    "rel_path": str(root_path.relative_to(self.script_dir)),
                    "xml_files": [f for f in files if f.endswith(".xml")],
                    "bin_files": [f for f in files if f.endswith(".bin")],
                    "size_gb": round(total_size / (1024**3), 2),
                    "is_current": str(root_path) == current,
                }
            )
        return results

    def get_model_path(self) -> Path:
        path = Path(self.server.model_path)
        if not path.is_absolute():
            path = self.script_dir / path
        return path

    def get_ovms_path(self) -> Path:
        if self.system.ovms_exe_path:
            p = Path(self.system.ovms_exe_path)
            if p.exists():
                return p
        extract_dir = self.data_dir / "ovms_server"
        if extract_dir.exists():
            for found in extract_dir.rglob("ovms.exe"):
                return found
        return self.data_dir / "ovms.exe"

    def get_log_path(self) -> Path:
        return self.script_dir / self.system.log_dir

    def openai_model_id(self) -> str:
        name = self.openhands.model_name or self.server.model_name
        if not name or name == "Not Set":
            return "openai/not-set"
        if name.startswith("openai/"):
            return name
        return f"openai/{name}"

    def display_config(self) -> None:
        print("\n" + "=" * 80)
        print(f"{APP_NAME} Configuration")
        print("=" * 80)
        print("\n  Server Configuration:")
        print(f"   Host: {self.server.host}")
        print(f"   REST port: {self.server.port}")
        print(f"   gRPC port: {self.server.grpc_port}")
        print(f"   Model: {self.server.model_name}")
        print(f"   Model Path: {self.server.model_path}")
        print(
            f"   Model Path Valid: {'[OK]' if self.is_model_path_set() else '[X] Not configured'}"
        )
        print(f"   Tool parser: {self.server.tool_parser or '(none)'}")
        print("\n  OpenHands Integration:")
        print(f"   API Base: {self.openhands.api_base}")
        print(f"   LiteLLM model: {self.openai_model_id()}")
        print(f"   Max Iterations: {self.openhands.max_iterations}")
        print(f"   Local Runtime: {self.openhands.local_runtime}")


config = ConfigManager()

VERSION = "1.0.3"
APP_NAME = "Ovme-Server-Qwen"
DESCRIPTION = (
    "OpenVINO Model Server for Qwen LLMs — OpenHands autonomous agent integration"
)

AVAILABLE_MODELS = [
    {
        "name": "tvall43-Qwen3.6-35B-A3B-heretic-int4-ov",
        "size": "35B (MoE 3B active)",
        "quantization": "INT4",
        "url": "local",
        "description": (
            "Heretic fine-tune. MoE keeps CPU tokens/sec high. Best current "
            "bet for OpenHands tool-calling on AVX2."
        ),
        "memory_required": "20GB",
        "performance": "Very High (MoE AVX2)",
        "openhands_fit": "Recommended",
    },
    {
        "name": "Qwen3.8-27B-Uncensored-int4-ov",
        "size": "27B",
        "quantization": "INT4",
        "url": "local",
        "description": (
            "Qwen 3.8 27B uncensored. Uncensored SFT often weakens strict "
            "tool-call JSON — test before committing an agent run."
        ),
        "memory_required": "16GB",
        "performance": "High",
        "openhands_fit": "Test first",
    },
    {
        "name": "Qwen3.6-27B-AEON-Ultimate-Uncensored-BF16-int4-ov",
        "size": "27B",
        "quantization": "BF16-INT4",
        "url": "local",
        "description": (
            "AEON Ultimate Uncensored. Same tool-calling caveat as other "
            "uncensored fine-tunes."
        ),
        "memory_required": "16GB",
        "performance": "Medium-High",
        "openhands_fit": "Test first",
    },
]