"""
OVMS-Server-Qwen Installer
Standalone script for dependency installation, hardware detection, and configuration.
Compatible with Windows 10 22H2, Windows 11, Python 3.12+.
"""

import os
import sys
import time
import platform
import subprocess
import json
import configparser
import urllib.request
import urllib.error
import shutil
import zipfile
from pathlib import Path

class OVMSInstaller:
    def __init__(self):
        self.script_dir = Path(__file__).parent.absolute()
        self.data_dir = self.script_dir / "data"
        self.venv_dir = self.script_dir / "venv"
        self.settings_file = self.data_dir / "settings.json"
        self.constants_file = self.data_dir / "constants.ini"
        
        # Create directories if they don't exist
        self.data_dir.mkdir(exist_ok=True)
        
        # Default settings - Updated for OpenHands and Qwen 3.6 35B
        self.default_settings = {
            "server_config": {
                "host": "127.0.0.1",
                "port": 8000,
                "log_level": "INFO",
                "model_name": "tvall43-Qwen3.6-35B-A3B-heretic-int4-ov",
                "model_path": "models/OpenVINO/tvall43-Qwen3.6-35B-A3B-heretic-int4-ov",
                "max_tokens": 4096,
                "temperature": 0.7,
                "top_p": 0.9,
                "repeat_penalty": 1.1
            },
            "openhands_integration": {
                "api_base": "http://127.0.0.1:8000/v1",
                "api_key": "ovms-local-key",
                "model_name": "tvall43-Qwen3.6-35B-A3B-heretic-int4-ov",
                "max_iterations": 50,
                "local_runtime": True
            },
            "system_config": {
                "python_version": "3.12",
                "openvino_version": "2026.2.1",
                "ovms_version": "2026.2.1",
                "data_dir": "data",
                "venv_dir": "venv",
                "log_dir": "data/logs",
                "cache_dir": "data/cache"
            }
        }

    def check_python_version(self):
        """Check if Python version meets minimum requirement"""
        if sys.version_info < (3, 12):
            print("❌ ERROR: Python 3.12 or later is required!")
            print(f"   Current version: {sys.version}")
            return False
        print(f"✓ Python version: {sys.version.split()[0]}")
        return True

    def detect_system(self):
        """Detect system architecture and capabilities"""
        print("\n🔍 Detecting system information...")
        
        # Try importing psutil, install if missing
        try:
            import psutil
        except ImportError:
            print("   Installing psutil for system detection...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "psutil", "--quiet"])
            import psutil
            
        try:
            import cpuinfo
        except ImportError:
            print("   Installing py-cpuinfo...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "py-cpuinfo", "--quiet"])
            import cpuinfo

        physical_cores = psutil.cpu_count(logical=False) or os.cpu_count()
        logical_cores = psutil.cpu_count(logical=True) or os.cpu_count()
        ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
        
        cpu_info = cpuinfo.get_cpu_info()
        avx_support = cpu_info.get('flags', [])
        avx2 = 'avx2' in avx_support
        avx512 = 'avx512f' in avx_support
        
        system_info = {
            "os": platform.system(),
            "os_version": platform.version(),
            "architecture": platform.machine(),
            "processor": cpu_info.get('brand', platform.processor()),
            "physical_cores": physical_cores,
            "logical_cores": logical_cores,
            "ram_gb": ram_gb,
            "avx2": avx2,
            "avx512": avx512
        }
        
        print(f"   OS: {system_info['os']} {system_info['os_version']}")
        print(f"   Architecture: {system_info['architecture']}")
        print(f"   CPU: {system_info['processor']}")
        print(f"   Physical Cores: {physical_cores}")
        print(f"   Logical Cores: {logical_cores}")
        print(f"   RAM: {ram_gb} GB")
        print(f"   AVX2 Support: {'✓' if avx2 else '✗'}")
        print(f"   AVX-512 Support: {'✓' if avx512 else '✗'}")
        
        return system_info

    def create_virtualenv(self):
        """Create Python virtual environment, removing corrupted ones if necessary"""
        print("\n🐍 Creating Python virtual environment...")
        
        venv_python = self.venv_dir / "Scripts" / "python.exe"
        
        # If python.exe exists, venv is valid
        if venv_python.exists():
            print("   ✓ Virtual environment already exists and is valid. Skipping creation.")
            return True
            
        # If folder exists but python.exe doesn't, it's corrupted. Remove it.
        if self.venv_dir.exists():
            print("   -> Corrupted or incomplete venv directory found. Removing...")
            try:
                shutil.rmtree(self.venv_dir)
            except Exception as e:
                print(f"   ✗ Could not remove corrupted venv: {e}")
                return False
        
        try:
            # Use subprocess to ensure proper pip bootstrapping on Windows
            subprocess.check_call([sys.executable, "-m", "venv", str(self.venv_dir)])
            print(f"   ✓ Virtual environment created at: {self.venv_dir}")
            return True
            
        except Exception as e:
            print(f"   ✗ Error creating virtual environment: {e}")
            return False

    def install_dependencies(self):
        """Install required Python packages into the venv"""
        print("\n📦 Installing dependencies into virtual environment...")
        
        venv_python = str(self.venv_dir / "Scripts" / "python.exe")
        if not os.path.exists(venv_python):
            print(f"   ✗ Venv python not found at {venv_python}")
            return False

        # Removed openvino-model-server (it's a binary, not a pip package)
        # Removed strict 2026.3.0 pinning to prevent version not found errors
        requirements = [
            "openvino",
            "openvino-genai",
            "transformers>=4.40.0",
            "optimum[intel]>=1.20.0",
            "accelerate>=0.30.0",
            "huggingface_hub>=0.24.0",
            "pydantic>=2.5.0",
            "uvicorn>=0.30.0",
            "fastapi>=0.110.0",
            "psutil>=6.0.0",
            "py-cpuinfo>=9.0.0",
            "requests>=2.32.0",
            "tqdm>=4.66.0"
        ]
        
        # Upgrade pip first
        print("   -> Upgrading pip...")
        subprocess.check_call([venv_python, "-m", "pip", "install", "--upgrade", "pip", "--quiet"])
        
        all_success = True
        for package in requirements:
            print(f"   -> Installing {package}...")
            try:
                subprocess.check_call([
                    venv_python, "-m", "pip", "install", package, "--quiet"
                ])
            except subprocess.CalledProcessError as e:
                print(f"   ✗ Failed to install {package}: {e}")
                all_success = False
        
        if all_success:
            print("\n✅ All dependencies installed successfully!")
        else:
            print("\n⚠️ Some dependencies failed to install. Please check errors above.")
        
        return True

    def download_ovms_binary(self):
        """Download and extract OpenVINO Model Server binary for Windows.
        Uses resumable chunked downloads to prevent connection drops,
        and keeps all packaged DLLs together.
        """
        print("\n⬇️  Downloading OpenVINO Model Server binary...")

        ovms_zip_url = "https://storage.openvinotoolkit.org/repositories/openvino_model_server/packages/2026.2.1/ovms_windows_2026.2.1_python_on.zip"
        zip_path = self.data_dir / "ovms.zip"
        ovms_extract_dir = self.data_dir / "ovms_server"
        expected_size = 126218417  # Hardcoded from your log to verify integrity

        # Ensure settings file exists so we can save the path later
        if not self.settings_file.exists():
            with open(self.settings_file, 'w') as f:
                json.dump(self.default_settings, f, indent=2)

        # Check if already extracted and valid in settings
        with open(self.settings_file, 'r') as f:
            existing_settings = json.load(f)
        
        ovms_path_str = existing_settings.get('system_config', {}).get('ovms_exe_path', '')
        if ovms_path_str and Path(ovms_path_str).exists():
            print("   ✓ Valid OVMS binary already found in settings. Skipping download.")
            return True

        # Clean up corrupted extraction directory if it exists
        if ovms_extract_dir.exists():
            shutil.rmtree(ovms_extract_dir, ignore_errors=True)
        ovms_extract_dir.mkdir(parents=True, exist_ok=True)

        # Clean up bad zip files (if larger than expected somehow)
        if zip_path.exists() and zip_path.stat().st_size > expected_size:
            try: os.remove(zip_path)
            except: pass

        download_success = False
        max_retries = 5

        for attempt in range(1, max_retries + 1):
            existing_size = zip_path.stat().st_size if zip_path.exists() else 0
            
            # If file is already fully downloaded, verify and break
            if existing_size == expected_size:
                print("   ✓ File already fully downloaded.")
                download_success = True
                break

            print(f"\n   Attempt {attempt}/{max_retries}...")
            if existing_size > 0:
                print(f"   Resuming from {existing_size / (1024*1024):.1f} MB...")
            else:
                print(f"   Starting new download...")

            try:
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                    'Accept': 'application/zip,application/octet-stream,*/*',
                    'Accept-Encoding': 'identity',
                }
                if existing_size > 0:
                    headers['Range'] = f'bytes={existing_size}-'

                req = urllib.request.Request(ovms_zip_url, headers=headers)
                
                with urllib.request.urlopen(req, timeout=60) as response:
                    code = response.getcode()
                    
                    if code == 206:  # 206 Partial Content (Resume successful)
                        mode = 'ab'
                        total_size = existing_size + int(response.headers.get('Content-Length', 0))
                        current = existing_size
                    elif code == 200:  # 200 OK (Server ignored range request or fresh start)
                        mode = 'wb'
                        total_size = int(response.headers.get('Content-Length', expected_size))
                        current = 0
                        existing_size = 0
                    else:
                        print(f"   ✗ Unexpected HTTP code: {code}")
                        break
                        
                    print(f"   Expected total size: {total_size / (1024*1024):.1f} MB")
                    chunk_size = 1024 * 1024
                    last_pct = -10
                    
                    with open(zip_path, mode) as out_file:
                        while True:
                            try:
                                chunk = response.read(chunk_size)
                            except Exception as read_err:
                                print(f"\n   ⚠️ Connection dropped: {read_err}")
                                break
                                
                            if not chunk:
                                break
                            out_file.write(chunk)
                            current += len(chunk)
                            
                            if total_size > 0:
                                pct = int((current / total_size) * 100)
                                if pct - last_pct >= 10:
                                    print(f"   ▸ {current / (1024*1024):6.1f} / {total_size / (1024*1024):6.1f} MB  ({pct:3d}%)")
                                    last_pct = pct

                # Verify size after stream ends
                actual_size = zip_path.stat().st_size if zip_path.exists() else 0
                if actual_size == expected_size:
                    print(f"   ✓ Stream finished: {actual_size / (1024*1024):.1f} MB received")
                    download_success = True
                    break
                else:
                    print(f"   ✗ Size mismatch. Expected {expected_size}, got {actual_size}. Will retry...")
                    time.sleep(3)

            except Exception as e:
                print(f"   ✗ Error: {type(e).__name__}: {e}")
                time.sleep(3)

        # Fallback to PowerShell if Python fails
        if not download_success:
            print("\n   ⚠️  Python resumable download failed. Falling back to PowerShell...")
            try:
                if zip_path.exists():
                    os.remove(zip_path) # PS doesn't resume easily
                    
                ps_script = (
                    "$ProgressPreference = 'SilentlyContinue'; "
                    f"Invoke-WebRequest -Uri '{ovms_zip_url}' "
                    f"-OutFile '{zip_path}' "
                    "-UseBasicParsing "
                    "-UserAgent 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' "
                    "-TimeoutSec 600"
                )
                subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script], timeout=700)
                
                if zip_path.exists() and zip_path.stat().st_size == expected_size:
                    print("   ✓ PowerShell download complete.")
                    download_success = True
                else:
                    print("   ✗ PowerShell download failed or size mismatch.")
            except Exception as e:
                print(f"   ✗ PowerShell fallback error: {e}")

        if not download_success:
            print(f"\n   ✗ All automatic download attempts failed.")
            return False

        # Verify ZIP magic
        with open(zip_path, 'rb') as f:
            magic = f.read(4)
        if magic != b'PK\x03\x04':
            print("   ✗ Invalid ZIP magic bytes. File is corrupt.")
            return False

        # Extract
        print("\n   -> Extracting zip file...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(ovms_extract_dir)
            print("   ✓ Extraction complete")
        except Exception as e:
            print(f"   ✗ Extraction error: {e}")
            return False

        # Find ovms.exe inside the extracted folder
        extracted_exe = None
        for root, dirs, files in os.walk(ovms_extract_dir):
            for file in files:
                if file.lower() == "ovms.exe":
                    extracted_exe = Path(root) / file
                    break
            if extracted_exe:
                break

        if not extracted_exe:
            print("   ✗ Could not find ovms.exe inside the extracted archive.")
            return False

        print(f"   ✓ Found ovms.exe at: {extracted_exe}")

        # Save this path to settings.json so configure.py can find it
        # We leave ALL files exactly where they were extracted so DLLs are found!
        if 'system_config' not in existing_settings:
            existing_settings['system_config'] = self.default_settings['system_config']
            
        existing_settings['system_config']['ovms_exe_path'] = str(extracted_exe)
        
        with open(self.settings_file, 'w') as f:
            json.dump(existing_settings, f, indent=2)
        print("   ✓ Saved executable path to settings.json")

        # Cleanup zip
        try: os.remove(zip_path)
        except: pass

        return True

    def create_constants_ini(self, system_info: dict):
        """Create constants.ini with hardware info for thread optimization"""
        print("\n⚙️  Creating constants.ini for hardware optimization...")
        
        config_parser = configparser.ConfigParser()
        config_parser['HARDWARE'] = {
            'PhysicalCores': str(system_info['physical_cores']),
            'LogicalCores': str(system_info['logical_cores']),
            'RAM_GB': str(system_info['ram_gb']),
            'OptimalThreads': '0',  # Will be updated by ThreadOptimizer
            'AffinityStart': '2'   # Skip cores 0 and 1 for Windows OS fluidity
        }
        
        with open(self.constants_file, 'w') as f:
            config_parser.write(f)
        
        print(f"   ✓ Hardware constants saved to: {self.constants_file}")

    def create_settings_json(self):
        """Create or update settings.json"""
        print("\n📁 Creating settings configuration...")
        
        if self.settings_file.exists():
            print("   ✓ Existing settings.json found. Keeping current settings.")
            return True
            
        with open(self.settings_file, 'w') as f:
            json.dump(self.default_settings, f, indent=2)
        
        print(f"   ✓ Settings saved to: {self.settings_file}")
        return True

    def create_directory_structure(self):
        """Create required directory structure"""
        print("\n📂 Creating directory structure...")
        
        directories = [
            self.data_dir,
            self.data_dir / "logs",
            self.data_dir / "config",
            self.data_dir / "cache",
            self.script_dir / "models",
            self.script_dir / "models" / "OpenVINO",
            self.script_dir / "scripts",
            self.script_dir / "output"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"   ✓ Ensured: {directory.relative_to(self.script_dir)}")
        
        return True

    def verify_installation(self):
        """Verify that all components are installed correctly"""
        print("\n✅ Verifying installation...")
        
        venv_python = self.venv_dir / "Scripts" / "python.exe"
        
        # Check if OVMS path exists in settings
        with open(self.settings_file, 'r') as f:
            settings = json.load(f)
        ovms_path_str = settings.get('system_config', {}).get('ovms_exe_path', '')
        ovms_valid = ovms_path_str != "" and Path(ovms_path_str).exists()
        
        checks = [
            ("Virtual environment", venv_python.exists()),
            ("OVMS binary", ovms_valid),
            ("Settings file", self.settings_file.exists()),
            ("Constants file", self.constants_file.exists()),
            ("Data directory", self.data_dir.exists()),
            ("Models directory", (self.script_dir / "models").exists()),
            ("Scripts directory", (self.script_dir / "scripts").exists())
        ]
        
        all_passed = True
        for name, condition in checks:
            status = "✓" if condition else "✗"
            print(f"   {status} {name}")
            if not condition:
                all_passed = False
        
        if all_passed:
            print("\n🎉 Installation completed successfully!")
        else:
            print("\n⚠️  Installation completed with errors. Please check the messages above.")
        
        return all_passed

    def install(self):
        """Main installation method"""
        print("\n" + "="*80)
        print("OVMS-Server-Qwen Installer")
        print("="*80)
        print("This installer will set up the environment for hosting Qwen 3.6/3.8 models")
        print("with OpenVINO Model Server for use with the OpenHands autonomous agent.")
        print("\nSystem Requirements:")
        print("- Windows 10 22H2 or Windows 11")
        print("- Python 3.12 or later")
        print("- 20GB+ RAM recommended for 35B models")
        print("- 50GB free disk space")
        print("\n")
        
        # 1. Check Python version
        if not self.check_python_version():
            return False
        
        # 2. Detect System Hardware
        system_info = self.detect_system()
        
        # 3. Create Directory Structure
        if not self.create_directory_structure():
            return False
        
        # 4. Create Virtual Environment (with corrupted venv check)
        if not self.create_virtualenv():
            return False
        
        # 5. Install Dependencies
        if not self.install_dependencies():
            return False
        
        # 6. Download OVMS Binary
        if not self.download_ovms_binary():
            return False
        
        # 7. Create Constants.ini
        self.create_constants_ini(system_info)
        
        # 8. Create Settings.json
        if not self.create_settings_json():
            return False
        
        # 9. Verify Installation
        if not self.verify_installation():
            return False
        
        return True

if __name__ == "__main__":
    # Ensure we are running in the correct environment context
    installer = OVMSInstaller()
    success = installer.install()
    
    if not success:
        print("\n❌ Installation failed!")
        sys.exit(1)
    
    print("\nPress Enter to exit...")
    input()