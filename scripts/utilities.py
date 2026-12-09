"""
Ovme-Server-Qwen Utilities Module
System ops, hardware detection, CPU thread optimization, OpenHands config.
"""

from __future__ import annotations

import configparser
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# --- inline sys.path setup ---
_HERE = Path(__file__).parent.absolute()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
# -----------------------------

try:
    import psutil
except ImportError:
    print("Installing psutil for system detection...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "psutil", "--quiet"])
    import psutil

try:
    import cpuinfo
except ImportError:
    print("Installing py-cpuinfo...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "py-cpuinfo", "--quiet"]
    )
    import cpuinfo

try:
    import requests
except ImportError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "requests", "--quiet"]
    )
    import requests


class SystemUtils:
    """System utility functions."""

    @staticmethod
    def get_system_info() -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "os": platform.system(),
            "os_version": platform.version(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "python_version": sys.version,
            "python_path": sys.executable,
            "cpu_count": os.cpu_count(),
            "memory_total": psutil.virtual_memory().total,
            "memory_available": psutil.virtual_memory().available,
            "memory_percent": psutil.virtual_memory().percent,
        }
        try:
            disk = psutil.disk_usage(str(Path.home().anchor or "/"))
            info["disk_total"] = disk.total
            info["disk_used"] = disk.used
            info["disk_free"] = disk.free
            info["disk_percent"] = disk.percent
        except Exception:
            info["disk_total"] = 0

        cpu_info = cpuinfo.get_cpu_info()
        info["cpu_brand"] = cpu_info.get("brand_raw") or cpu_info.get(
            "brand", platform.processor()
        )
        info["cpu_hz"] = cpu_info.get("hz_advertised")
        info["physical_cores"] = psutil.cpu_count(logical=False) or os.cpu_count()
        info["logical_cores"] = psutil.cpu_count(logical=True) or os.cpu_count()

        flags = cpu_info.get("flags", [])
        info["avx2"] = "avx2" in flags
        info["avx512"] = "avx512f" in flags
        info["avx512_vnni"] = "avx512_vnni" in flags
        info["openvino_compatible"] = info["avx2"] or info["avx512"]
        return info

    @staticmethod
    def check_python_version(min_version: Tuple[int, int, int] = (3, 12, 0)) -> bool:
        return sys.version_info[:3] >= min_version

    @staticmethod
    def check_memory_requirements(model_size: str = "27B") -> bool:
        required_memory = {
            "27B": 16 * 1024 * 1024 * 1024,
            "35B": 20 * 1024 * 1024 * 1024,
        }
        required = required_memory.get(model_size, 16 * 1024 * 1024 * 1024)
        return psutil.virtual_memory().total >= required

    @staticmethod
    def check_disk_space(required_gb: int = 50) -> bool:
        try:
            disk_usage = psutil.disk_usage(str(Path.home().anchor or "/"))
            return disk_usage.free >= required_gb * 1024 * 1024 * 1024
        except Exception:
            return True

    @staticmethod
    def get_cpu_usage() -> float:
        return psutil.cpu_percent(interval=1)

    @staticmethod
    def get_memory_usage() -> Dict[str, Any]:
        mem = psutil.virtual_memory()
        return {
            "total": mem.total,
            "available": mem.available,
            "used": mem.used,
            "percent": mem.percent,
        }

    @staticmethod
    def create_directory(path: Path) -> bool:
        try:
            path.mkdir(parents=True, exist_ok=True)
            return True
        except Exception as e:
            print(f"Error creating directory {path}: {e}")
            return False

    @staticmethod
    def delete_directory(path: Path) -> bool:
        try:
            if path.exists():
                shutil.rmtree(path)
            return True
        except Exception as e:
            print(f"Error deleting directory {path}: {e}")
            return False

    @staticmethod
    def format_size(num_bytes: int) -> str:
        size = float(num_bytes)
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size < 1024:
                return f"{size:.2f} {unit}"
            size /= 1024
        return f"{size:.2f} PB"


class ModelUtils:
    """Model utility functions."""

    @staticmethod
    def get_model_info(model_name: str) -> Optional[Dict[str, Any]]:
        from configure import AVAILABLE_MODELS
        for model in AVAILABLE_MODELS:
            if model["name"] == model_name:
                return model
        return None

    @staticmethod
    def validate_model_path(model_path: Path) -> bool:
        if not model_path.exists() or not model_path.is_dir():
            return False
        xml_stems = {f.stem for f in model_path.glob("*.xml")}
        bin_stems = {f.stem for f in model_path.glob("*.bin")}
        return len(xml_stems & bin_stems) > 0

    @staticmethod
    def get_model_files(model_path: Path) -> Dict[str, Any]:
        if not model_path.exists() or not model_path.is_dir():
            return {"valid": False, "files": []}
        xml_stems = {f.stem for f in model_path.glob("*.xml")}
        bin_stems = {f.stem for f in model_path.glob("*.bin")}
        common = xml_stems & bin_stems
        files_info = []
        total_size = 0
        for stem in common:
            xml_file = model_path / f"{stem}.xml"
            bin_file = model_path / f"{stem}.bin"
            xml_size = xml_file.stat().st_size if xml_file.exists() else 0
            bin_size = bin_file.stat().st_size if bin_file.exists() else 0
            total_size += xml_size + bin_size
            files_info.append(
                {
                    "stem": stem,
                    "xml": str(xml_file),
                    "bin": str(bin_file),
                    "xml_size": xml_size,
                    "bin_size": bin_size,
                }
            )
        return {
            "valid": len(common) > 0,
            "files": files_info,
            "total_size_gb": round(total_size / (1024**3), 2),
        }

    @staticmethod
    def scan_models_directory(models_dir: Path) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if not models_dir.exists():
            return results
        for root, _dirs, files in os.walk(models_dir):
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
                    "size_gb": round(total_size / (1024**3), 2),
                    "xml_files": [f for f in files if f.endswith(".xml")],
                    "bin_files": [f for f in files if f.endswith(".bin")],
                }
            )
        return results


class OpenHandsUtils:
    """OpenHands integration utilities."""

    @staticmethod
    def generate_config_toml() -> str:
        from configure import config
        oh = config.openhands
        runtime_str = "local" if oh.local_runtime else "docker"
        model_id = config.openai_model_id()
        return f"""# OpenHands Configuration
# Generated by Ovme-Server-Qwen
#
# LiteLLM needs the openai/ prefix for any OpenAI-compatible server.
# OVMS still serves the bare model name (folder name) on /v1/chat/completions.

[core]
max_iterations = {oh.max_iterations}
runtime = "{runtime_str}"
workspace_base = "./output"

[llm]
model = "{model_id}"
base_url = "{oh.api_base}"
api_key = "{oh.api_key}"
temperature = {config.server.temperature}
timeout = 600
caching_prompt = false
"""

    @staticmethod
    def save_config_toml() -> Path:
        from configure import config
        toml_path = config.data_dir / "openhands_config.toml"
        toml_path.write_text(OpenHandsUtils.generate_config_toml(), encoding="utf-8")
        print(f"   [OK] OpenHands config.toml generated at: {toml_path}")
        return toml_path

    @staticmethod
    def test_openhands_connection(api_base: str, api_key: str, model_name: str) -> bool:
        base = api_base.rstrip("/")
        served = model_name[7:] if model_name.startswith("openai/") else model_name
        try:
            ok = False
            for path in ("/models", "/health"):
                try:
                    response = requests.get(f"{base}{path}", timeout=10)
                    if response.status_code == 200:
                        ok = True
                        break
                except requests.RequestException:
                    continue
            if not ok:
                print("   [X] Server is not answering /v1/models or /v1/health")
                return False

            payload = {
                "model": served,
                "messages": [{"role": "user", "content": "Reply with the word pong."}],
                "max_tokens": 8,
                "temperature": 0.0,
            }
            response = requests.post(
                f"{base}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=60,
            )
            if response.status_code != 200:
                print(f"   [X] Chat test HTTP {response.status_code}: {response.text[:300]}")
                return False
            return True
        except Exception as e:
            print(f"   [X] Connection error: {e}")
            return False


class ThreadOptimizer:
    """Dynamic CPU thread testing for AVX2 OpenVINO inference."""

    @staticmethod
    def _ini_path() -> Path:
        return Path(__file__).parent.parent / "data" / "constants.ini"

    @staticmethod
    def load_constants() -> Dict[str, Any]:
        """Reads hardware constants. Installer writes this, main program only reads."""
        ini_path = ThreadOptimizer._ini_path()
        parser = configparser.ConfigParser()
        parser.read(ini_path, encoding="utf-8")
        hw = parser["HARDWARE"] if "HARDWARE" in parser else {}
        return {
            "physical_cores": int(hw.get("PhysicalCores", os.cpu_count() or 4)),
            "logical_cores": int(hw.get("LogicalCores", os.cpu_count() or 4)),
            "ram_gb": float(hw.get("RAM_GB", 0.0)),
            "affinity_start": int(hw.get("AffinityStart", 2)),
        }

    @staticmethod
    def get_affinity_list(num_threads: int, start_core: int = 2) -> List[int]:
        return [start_core + i for i in range(num_threads)]

    @staticmethod
    def run_benchmark(api_base: str, model_name: str) -> float:
        """Run a short completion and return tokens per second."""
        print("   Running benchmark inference (this may take a few seconds)...")
        start_time = time.time()
        served = model_name[7:] if model_name.startswith("openai/") else model_name
        base = api_base.rstrip("/")
        if not base.endswith("/v1"):
            chat_url = f"{base}/v1/chat/completions"
        else:
            chat_url = f"{base}/chat/completions"
        try:
            payload = {
                "model": served,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Write a Python class for a basic linked list "
                            "with add and remove methods."
                        ),
                    }
                ],
                "max_tokens": 200,
                "temperature": 0.2,
                "stream": False,
            }
            response = requests.post(chat_url, json=payload, timeout=180)
            if response.status_code != 200:
                print(f"   [X] Benchmark failed: HTTP {response.status_code}")
                return 0.0
            data = response.json()
            content = (
                data.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
            )
            if "usage" in data and "completion_tokens" in data["usage"]:
                tokens_generated = data["usage"]["completion_tokens"]
            else:
                tokens_generated = int(len(content.split()) * 1.3)
            elapsed = time.time() - start_time
            tps = tokens_generated / elapsed if elapsed > 0 else 0
            print(
                f"   Generated {tokens_generated} tokens in {elapsed:.1f}s "
                f"({tps:.1f} tok/s)"
            )
            return tps
        except Exception as e:
            print(f"   [X] Benchmark error: {e}")
            return 0.0

    @staticmethod
    def execute_thread_test(server_manager) -> int:
        """Returns the optimal thread count, or 0 if every test failed."""
        from configure import config

        print("\n" + "=" * 60)
        print("Starting Thread Optimization Test")
        print("=" * 60)

        constants = ThreadOptimizer.load_constants()
        max_cores = constants["physical_cores"]
        start_core = constants["affinity_start"]

        max_testable_threads = min(max_cores - start_core, 14)
        if max_testable_threads < 2:
            print("   [X] Not enough physical cores to run optimization test.")
            return 0

        best_tps = 0.0
        best_threads = 0           
        any_measured = False       
        current_threads = 2
        api_base = f"http://{config.server.host}:{config.server.port}"

        while current_threads <= max_testable_threads:
            core_list = ThreadOptimizer.get_affinity_list(current_threads, start_core)
            print(f"\n  Testing with {current_threads} threads (Cores: {core_list})...")

            if server_manager.is_running:
                server_manager.stop_server()
                time.sleep(2)

            server_manager._test_thread_count = current_threads
            server_manager._test_affinity = core_list

            started_ok = server_manager.start_server_with_affinity(core_list)
            if not started_ok:
                print(f"   [X] Failed to start server with {current_threads} threads.")
                if server_manager.is_running:
                    server_manager.stop_server()
                break

            print("   Waiting for model to settle...")
            time.sleep(8)
            tps = ThreadOptimizer.run_benchmark(api_base, config.server.model_name)
            server_manager.stop_server()

            if tps <= 0.0:
                print("   [X] Benchmark did not produce a token rate.")
                current_threads += 2
                continue

            any_measured = True

            if best_threads == 0 or tps > best_tps * 1.02:
                best_tps = tps
                best_threads = current_threads
                print(f"   [OK] New best performance: {tps:.1f} tok/s")
            else:
                print(
                    f"   [!] Performance dropped or did not improve "
                    f"(Best: {best_tps:.1f} tok/s). Stopping test."
                )
                break

            current_threads += 2

        server_manager._test_thread_count = None
        server_manager._test_affinity = None

        if any_measured and best_threads > 0:
            # Save to settings.json (SystemConfig)
            config.update_system_config(optimal_threads=best_threads)
            print(f"\n   [OK] Optimal thread count ({best_threads}) saved to settings.json")
            print(
                f"\n  Optimization complete. Optimal threads: {best_threads} "
                f"(Speed: {best_tps:.1f} tok/s)"
            )
        else:
            print(
                "\n  [X] Optimization failed — no valid benchmark was measured. "
                "settings.json left unchanged."
            )
            print("      Check ovms_server.log for the actual OVMS error.")

        return best_threads


system_utils = SystemUtils()
model_utils = ModelUtils()
openhands_utils = OpenHandsUtils()
thread_optimizer = ThreadOptimizer()


if __name__ == "__main__":
    print("System Information:")
    info = system_utils.get_system_info()
    for key, value in info.items():
        print(f"  {key}: {value}")