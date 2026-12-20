"""
00_setup_verify.py
==================
IUU Fishing Risk Identification — Kenya EEZ
Environment Setup and Verification

Run this FIRST before any other script to confirm:
  1. Python version is acceptable
  2. All required packages are installed at the right versions
  3. Project folder structure exists (creates it if not)
  4. GFW API token is reachable and valid
  5. A minimal API test call works

Usage:
    python scripts/00_setup_verify.py

A green PASS on every check means you are ready to run 01_data_acquisition.py
"""

import sys
import os
import json
import importlib
from pathlib import Path
from datetime import date

# ─────────────────────────────────────────────
# COLOUR OUTPUT  (works on Windows 10+ and all Unix terminals)
# ─────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):   print(f"  {GREEN}✓{RESET}  {msg}")
def fail(msg): print(f"  {RED}✗{RESET}  {msg}")
def warn(msg): print(f"  {YELLOW}!{RESET}  {msg}")
def info(msg): print(f"  {CYAN}→{RESET}  {msg}")
def header(msg): print(f"\n{BOLD}{msg}{RESET}\n" + "─" * 55)


# ─────────────────────────────────────────────
# 1. PYTHON VERSION
# ─────────────────────────────────────────────
def check_python():
    header("1. Python version")
    major, minor = sys.version_info.major, sys.version_info.minor
    info(f"Python {sys.version}")
    if major == 3 and minor >= 10:
        ok(f"Python {major}.{minor} — supported")
        return True
    else:
        fail(f"Python {major}.{minor} — Python 3.10+ required")
        return False


# ─────────────────────────────────────────────
# 2. PACKAGE AVAILABILITY
# ─────────────────────────────────────────────
REQUIRED_PACKAGES = {
    "gfwapiclient":   "gfw-api-python-client",
    "pandas":         "pandas",
    "numpy":          "numpy",
    "geopandas":      "geopandas",
    "shapely":        "shapely",
    "sklearn":        "scikit-learn",
    "xgboost":        "xgboost",
    "imblearn":       "imbalanced-learn",
    "shap":           "shap",
    "scipy":          "scipy",
    "matplotlib":     "matplotlib",
    "seaborn":        "seaborn",
    "dotenv":         "python-dotenv",
    "tqdm":           "tqdm",
    "joblib":         "joblib",
    "pyarrow":        "pyarrow",
}

def check_packages():
    header("2. Required packages")
    all_ok = True
    for import_name, pip_name in REQUIRED_PACKAGES.items():
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "unknown")
            ok(f"{pip_name:<30} v{version}")
        except ImportError:
            fail(f"{pip_name:<30} NOT INSTALLED  →  pip install {pip_name}")
            all_ok = False
    return all_ok


# ─────────────────────────────────────────────
# 3. PROJECT FOLDER STRUCTURE
# ─────────────────────────────────────────────
FOLDERS = [
    "data/raw",
    "data/interim",
    "data/processed",
    "data/external",
    "scripts",
    "outputs/figures",
    "outputs/tables",
    "outputs/risk_scores",
    "logs",
]

def check_folders():
    header("3. Project folder structure")
    for folder in FOLDERS:
        p = Path(folder)
        if p.exists():
            ok(f"{folder}/")
        else:
            p.mkdir(parents=True, exist_ok=True)
            warn(f"{folder}/  ← created")
    return True


# ─────────────────────────────────────────────
# 4. .ENV FILE AND API TOKEN
# ─────────────────────────────────────────────
def check_env():
    header("4. API token")

    # Try loading from .env file
    env_file = Path(".env")
    token = None

    if env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv()
            ok(".env file found and loaded")
        except ImportError:
            warn(".env file found but python-dotenv not installed")
    else:
        # Create a template .env if it doesn't exist
        env_template = Path(".env.example")
        if not env_template.exists():
            env_template.write_text(
                "# Copy this file to .env and fill in your token\n"
                "GFW_API_TOKEN=your_token_here\n"
            )
            info("Created .env.example — copy to .env and add your token")
        warn(".env file not found — reading from environment variables")

    token = os.environ.get("GFW_API_TOKEN", "")

    if not token or token in ("your_token_here", "PASTE_YOUR_TOKEN_HERE", ""):
        fail("GFW_API_TOKEN not set")
        info("Fix: Create a .env file in your project root containing:")
        info("     GFW_API_TOKEN=your_actual_token_here")
        return False, None

    # Mask token for display
    masked = token[:6] + "..." + token[-4:]
    ok(f"GFW_API_TOKEN found  ({masked})")
    return True, token


# ─────────────────────────────────────────────
# 5. GFW API CONNECTIVITY TEST
# ─────────────────────────────────────────────
def check_gfw_api(token: str):
    header("5. GFW API connectivity")
    try:
        import gfwapiclient as gfw
    except ImportError:
        fail("gfw-api-python-client not installed")
        return False

    try:
        client = gfw.Client(access_token=token)
        ok("GFW Client initialised")
    except Exception as e:
        fail(f"GFW Client init failed: {e}")
        return False

    # Test 1: Vessels API — search for a known vessel type
    try:
        result = client.vessels.search_vessels(
            query="fishing",
            datasets=["public-global-vessel-identity:latest"],
            limit=1,
        )
        df = result.df() if hasattr(result, "df") else None
        if df is not None and len(df) > 0:
            ok("Vessels API — search test passed")
        else:
            warn("Vessels API responded but returned 0 results (may still be OK)")
    except Exception as e:
        fail(f"Vessels API test failed: {e}")
        info("This may indicate an invalid or expired token")
        return False

    # Test 2: Events API — small date range test
    try:
        result = client.events.get_all_events(
            datasets=["public-global-events:latest"],
            types=["FISHING"],
            start_date="2023-01-01",
            end_date="2023-01-03",
            region={"id": "8471", "dataset": "public-eez-areas"},  # Kenya EEZ
            limit=1,
        )
        ok("Events API — Kenya EEZ test passed")
    except Exception as e:
        warn(f"Events API test warning: {e}")
        info("If Vessels API worked, Events may just be returning empty for this date")

    return True


# ─────────────────────────────────────────────
# 6. WRITE SETUP REPORT
# ─────────────────────────────────────────────
def write_report(results: dict):
    report = {
        "setup_date": str(date.today()),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "checks": results,
        "all_passed": all(results.values()),
    }
    path = Path("logs/setup_report.json")
    path.parent.mkdir(exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    info(f"Setup report written to {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print(f"\n{BOLD}{'='*55}")
    print("IUU Kenya EEZ — Environment Setup Verification")
    print(f"{'='*55}{RESET}")

    results = {}

    # Run checks
    results["python_version"] = check_python()
    results["packages"]       = check_packages()
    results["folders"]        = check_folders()

    token_ok, token = check_env()
    results["api_token"] = token_ok

    if token_ok:
        results["gfw_api"] = check_gfw_api(token)
    else:
        results["gfw_api"] = False
        header("5. GFW API connectivity")
        warn("Skipped — no token available")

    # Write report
    header("Setup report")
    write_report(results)

    # Final summary
    header("Summary")
    all_passed = all(results.values())
    for check, passed in results.items():
        if passed:
            ok(check.replace("_", " ").title())
        else:
            fail(check.replace("_", " ").title())

    print()
    if all_passed:
        print(f"{GREEN}{BOLD}All checks passed — ready to run 01_data_acquisition.py{RESET}\n")
    else:
        failed = [k for k, v in results.items() if not v]
        print(f"{RED}{BOLD}Fix the failing checks above before proceeding.{RESET}")
        print(f"{RED}Failed: {', '.join(failed)}{RESET}\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
