"""
Ovme-Server-Qwen Launcher
Main entry point for the console host.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.absolute()
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from configure import APP_NAME, VERSION, config  # noqa: E402
from displays import display  # noqa: E402
from servers import server_manager  # noqa: E402
from utilities import system_utils  # noqa: E402


def main() -> None:
    if not check_system_requirements():
        sys.exit(1)
    try:
        display.run()
    except KeyboardInterrupt:
        print(f"\n\nExiting {APP_NAME}...")
        if server_manager.is_running:
            print("Stopping server before exit...")
            server_manager.stop_server()
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)


def check_system_requirements() -> bool:
    print("\n" + "=" * 80)
    print(f"{APP_NAME} v{VERSION}")
    print("System Requirements Check")
    print("=" * 80)

    if not system_utils.check_python_version((3, 12, 0)):
        print("[X] Python 3.12 or later is required!")
        print(f"    Current version: {sys.version}")
        return False
    print(f"[OK] Python version: {sys.version.split()[0]}")

    if sys.platform != "win32":
        print("[!] This program is designed for Windows 10/11.")
        print(f"    Current OS: {sys.platform}")
    else:
        print("[OK] Operating system: Windows")

    mem_info = system_utils.get_memory_usage()
    print(f"[OK] Memory: {system_utils.format_size(mem_info['total'])} total")

    ovms_path = config.get_ovms_path()
    if not ovms_path.exists():
        print("[X] OVMS binary not found. Run Ovme-Server-Qwen.bat first")
        print("    (that launches installer.py on a fresh tree).")
        try:
            input("\nPress Enter to exit...")
        except EOFError:
            pass
        return False
    print(f"[OK] OVMS binary: {ovms_path}")

    print("\n[OK] All system requirements met.")
    time.sleep(0.6)
    return True


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
