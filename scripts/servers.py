"""
Ovme-Server-Qwen server module
Manages OpenVINO Model Server lifecycle, OpenAI-compatible API, CPU affinity.
Qwen 3.6/3.8 AVX2 CPU inference via OVMS --task text_generation.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, IO, List, Optional

# --- inline sys.path setup ---
_HERE = Path(__file__).parent.absolute()
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
# -----------------------------

from configure import config
from utilities import model_utils, thread_optimizer

try:
    import requests
except ImportError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "requests", "--quiet"]
    )
    import requests


class OVMSServerManager:
    """Manages a single OpenVINO Model Server instance."""

    def __init__(self) -> None:
        self.script_dir = Path(__file__).parent.parent.absolute()
        self.data_dir = self.script_dir / "data"
        self.venv_dir = self.script_dir / "venv"
        self.ovms_binary = config.get_ovms_path()
        self.log_dir = self.script_dir / config.system.log_dir
        self.model_dir = self.script_dir / "models"

        self.server_process: Optional[subprocess.Popen] = None
        self.server_thread: Optional[threading.Thread] = None
        self.is_running = False
        self.start_time: Optional[datetime] = None
        self._log_handle: Optional[IO[str]] = None

        self._test_thread_count: Optional[int] = None
        self._test_affinity: Optional[List[int]] = None

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "ovms_server.log"

        self._refresh_endpoints()

    def _refresh_endpoints(self) -> None:
        self.api_base = f"http://{config.server.host}:{config.server.port}"
        self.models_endpoint = f"{self.api_base}/v1/models"
        self.health_endpoint = f"{self.api_base}/v1/health"
        self.chat_endpoint = f"{self.api_base}/v1/chat/completions"

    def _get_optimal_threads(self) -> int:
        if self._test_thread_count:
            return self._test_thread_count
        # Read from settings.json (SystemConfig)
        if config.system.optimal_threads > 0:
            return config.system.optimal_threads
        # Fallback to hardware constants
        constants = thread_optimizer.load_constants()
        return max(2, constants["physical_cores"] - 2)

    def _get_affinity_list(self) -> List[int]:
        if self._test_affinity:
            return self._test_affinity
        constants = thread_optimizer.load_constants()
        start_core = constants["affinity_start"]
        return [start_core + i for i in range(self._get_optimal_threads())]

    def _build_ovms_command(self) -> List[str]:
        self.ovms_binary = config.get_ovms_path()
        model_path = config.get_model_path()
        thread_count = self._get_optimal_threads()
        plugin = {
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": "1",
            "INFERENCE_NUM_THREADS": str(thread_count),
            "ENABLE_CPU_PINNING": "YES",
        }
        cmd = [
            str(self.ovms_binary),
            "--model_name", config.server.model_name,
            "--model_path", str(model_path),
            "--task", "text_generation",
            "--target_device", config.server.target_device,
            "--rest_port", str(config.server.port),
            "--port", str(config.server.grpc_port),
            "--log_level", str(config.server.log_level).upper(),
            "--plugin_config", json.dumps(plugin),
        ]
        if config.server.tool_parser:
            cmd.extend(["--tool_parser", config.server.tool_parser])
        if config.server.reasoning_parser:
            cmd.extend(["--reasoning_parser", config.server.reasoning_parser])
        if config.server.cache_size_gb and config.server.cache_size_gb > 0:
            cmd.extend(["--cache_size", str(int(config.server.cache_size_gb))])
        return cmd

    def _popen_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        return kwargs

    def _build_env(self, thread_count: int) -> Dict[str, str]:
        env = os.environ.copy()

        # Make sure OVMS's binary dir (with its DLLs) is on PATH first.
        ovms_dir = str(self.ovms_binary.parent)
        env["PATH"] = ovms_dir + os.pathsep + env.get("PATH", "")

        # Thread hints.
        env["OMP_NUM_THREADS"] = str(thread_count)
        env["OV_NUM_THREADS"] = str(thread_count)

        # venv site-packages — the actual fix for "PythonInterpreterModule shutdown"
        venv_site_packages = self.venv_dir / "Lib" / "site-packages"
        if venv_site_packages.exists():
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                str(venv_site_packages)
                + (os.pathsep + existing_pp if existing_pp else "")
            )

        env.pop("PYTHONHOME", None)
        return env

    def _start_ovms_process(self, affinity_list: Optional[List[int]] = None) -> bool:
        self.ovms_binary = config.get_ovms_path()
        if not self.ovms_binary.exists():
            print("   [X] OVMS binary not found.")
            print("       Run Ovme-Server-Qwen.bat so the installer can fetch it.")
            return False

        self._refresh_endpoints()
        cmd = self._build_ovms_command()
        thread_count = self._get_optimal_threads()
        print(f"   -> Starting OVMS with {thread_count} inference threads...")
        print(f"   -> REST {config.server.port}  gRPC {config.server.grpc_port}")
        if affinity_list:
            print(f"   -> CPU affinity: cores {affinity_list}")

        venv_site_packages = self.venv_dir / "Lib" / "site-packages"
        if not venv_site_packages.exists():
            print("   [!] venv site-packages not found at:")
            print(f"       {venv_site_packages}")
            print("       OVMS will probably fail to import openvino_genai.")
            print("       Re-run installer.py to populate the venv.")

        env = self._build_env(thread_count)
        ovms_dir = str(self.ovms_binary.parent)  # <-- FIX: Define ovms_dir

        try:
            self._log_handle = open(
                self.log_file, "a", encoding="utf-8", errors="replace"
            )
            self._log_handle.write(
                f"\n--- {datetime.now().isoformat()} ---\n{' '.join(cmd)}\n"
                f"PYTHONPATH={env.get('PYTHONPATH','')}\n"
            )
            self._log_handle.flush()
            self.server_process = subprocess.Popen(
                cmd,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                cwd=ovms_dir,
                env=env,
                **self._popen_kwargs(),
            )
        except Exception as e:
            print(f"   [X] Error starting OVMS: {e}")
            self._close_log()
            return False

        if affinity_list:
            try:
                import psutil
                psutil.Process(self.server_process.pid).cpu_affinity(affinity_list)
            except Exception as e:
                print(f"   [!] Could not set CPU affinity: {e}")

        if not self._wait_for_server(timeout=config.server.load_timeout_sec):
            return False

        self.is_running = True
        self.start_time = datetime.now()
        print(f"   [OK] OVMS started (PID: {self.server_process.pid})")
        return True

    def _wait_for_server(self, timeout: int = 420) -> bool:
        print("   -> Waiting for the model to load into RAM...")
        print(f"      (up to {timeout}s — 27B/35B INT4 can take several minutes)")
        start = time.time()
        last_note = 0
        while time.time() - start < timeout:
            if self.server_process and self.server_process.poll() is not None:
                print(
                    f"   [X] Server exited unexpectedly with code "
                    f"{self.server_process.returncode}"
                )
                self._print_log_tail()
                self._close_log()
                return False
            if self._probe_ready():
                print("   [OK] Server is answering on the REST API")
                return True
            elapsed = int(time.time() - start)
            if elapsed - last_note >= 15:
                print(f"      still loading... {elapsed}s")
                last_note = elapsed
            time.sleep(2)
        print(f"   [X] Server did not become ready within {timeout} seconds")
        self._print_log_tail()
        return False

    def _probe_ready(self) -> bool:
        for url in (
            self.models_endpoint,
            f"{self.api_base}/v1/config",
            self.health_endpoint,
            f"{self.api_base}/v3/models",
        ):
            try:
                response = requests.get(url, timeout=2)
                if response.status_code == 200:
                    return True
            except requests.RequestException:
                continue
        return False

    def _print_log_tail(self) -> None:
        try:
            if self.log_file.exists():
                lines = self.log_file.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                tail = lines[-25:]
                if tail:
                    print("   --- ovms_server.log (tail) ---")
                    for line in tail:
                        print(f"   {line}")
        except Exception:
            pass

    def _close_log(self) -> None:
        if self._log_handle:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None

    def _stop_ovms_process(self) -> None:
        if not self.server_process:
            self.is_running = False
            return
        print("   -> Stopping OVMS...")
        pid = self.server_process.pid
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=20,
                )
            else:
                self.server_process.send_signal(signal.SIGTERM)
                try:
                    self.server_process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.server_process.kill()
        except Exception as e:
            print(f"   [!] Stop warning: {e}")
            try:
                self.server_process.kill()
            except Exception:
                pass
        self.server_process = None
        self.is_running = False
        self.start_time = None
        self._close_log()
        print("   [OK] OVMS process stopped")

    def _monitor_server(self) -> None:
        while self.is_running:
            try:
                if self.server_process and self.server_process.poll() is not None:
                    print(
                        f"\n   [X] Server process exited: {self.server_process.returncode}"
                    )
                    self.is_running = False
                    break
                if not self._probe_ready():
                    print("\n   [!] Warning: REST probe failed")
            except Exception as e:
                print(f"\n   [!] Monitor error: {e}")
            time.sleep(10)

    def start_server(self) -> bool:
        if self.is_running:
            print("   [!] Server is already running")
            return True

        if not config.is_model_path_set():
            print("   [X] No valid model path configured.")
            print("       Settings -> Set Custom Model Path")
            print("       or Settings -> Browse Models in .\\models")
            return False

        model_path = config.get_model_path()
        print("\n   -> Validating model path...")
        if not model_utils.validate_model_path(model_path):
            print(f"   [X] Model not found at: {model_path}")
            return False
        print(f"   [OK] Model path validated: {model_path}")
        print(f"   -> Model: {config.server.model_name}")

        if not self._start_ovms_process(self._get_affinity_list()):
            return False

        self.server_thread = threading.Thread(target=self._monitor_server, daemon=True)
        self.server_thread.start()

        if not self._test_api():
            print("   [!] Server started but API tests failed — check the log.")
            return False

        print("\n   [OK] Server started successfully")
        print(f"   -> API: {self.api_base}/v1")
        print(f"   -> Model: {config.server.model_name}")
        return True

    def start_server_with_affinity(self, affinity_list: List[int]) -> bool:
        """Used by ThreadOptimizer. Skips the chat smoke test."""
        if self.is_running:
            self.stop_server()
            time.sleep(2)
        return self._start_ovms_process(affinity_list)

    def stop_server(self) -> bool:
        if not self.is_running and not self.server_process:
            print("   [!] Server is not running")
            return True
        self.is_running = False
        if self.server_thread:
            self.server_thread.join(timeout=5)
            self.server_thread = None
        self._stop_ovms_process()
        print("\n   [OK] Server stopped")
        return True

    def restart_server(self) -> bool:
        self.stop_server()
        time.sleep(2)
        return self.start_server()

    def get_server_status(self) -> Dict[str, Any]:
        status: Dict[str, Any] = {
            "is_running": self.is_running,
            "process_id": self.server_process.pid if self.server_process else None,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "uptime": str(datetime.now() - self.start_time) if self.start_time else None,
            "api_endpoint": f"{self.api_base}/v1",
            "model_loaded": config.server.model_name,
            "health_status": "UNKNOWN",
        }
        if self.is_running:
            status["health_status"] = "HEALTHY" if self._probe_ready() else "UNREACHABLE"
        return status

    def _test_api(self) -> bool:
        print("\n   -> Testing API endpoints...")
        try:
            response = requests.get(self.models_endpoint, timeout=15)
            if response.status_code == 200:
                print("   [OK] /v1/models")
                try:
                    payload = response.json()
                    ids = [m.get("id") for m in payload.get("data", [])]
                    if ids and config.server.model_name not in ids:
                        print(f"   [!] Served ids {ids} (expected {config.server.model_name})")
                except Exception:
                    pass
            else:
                print(f"   [X] /v1/models failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"   [X] /v1/models error: {e}")
            return False

        try:
            payload = {
                "model": config.server.model_name,
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 8,
                "temperature": 0.2,
            }
            response = requests.post(
                self.chat_endpoint,
                json=payload,
                headers={"Authorization": f"Bearer {config.openhands.api_key}"},
                timeout=90,
            )
            if response.status_code == 200:
                print("   [OK] /v1/chat/completions")
                return True
            print(f"   [X] Chat endpoint failed: {response.status_code}")
            print(f"   Response: {response.text[:400]}")
            return False
        except Exception as e:
            print(f"   [X] Chat endpoint error: {e}")
            return False

    def cleanup(self) -> None:
        if self.is_running or self.server_process:
            self.stop_server()


server_manager = OVMSServerManager()


if __name__ == "__main__":
    if server_manager.start_server():
        input("\nPress Enter to stop server...")
        server_manager.stop_server()