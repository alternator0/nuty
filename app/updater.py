"""GitHub auto-updater for Nuty AI (downloads lightweight source updates & syncs new deps)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

from app.core.transcribe import APP_ROOT


def load_meta() -> dict:
    vf = APP_ROOT / "version.json"
    if vf.exists():
        try:
            return json.loads(vf.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"version": "1.0.0", "app_name": "Nuty AI", "github_repo": "", "author": "", "contact": ""}


def _parse_ver(v: str) -> tuple[int, ...]:
    nums = []
    for part in v.strip().lstrip("v").split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    return tuple(nums) or (0,)


def check_for_update(timeout: float = 5.0) -> Optional[dict]:
    """
    Check GitHub for a newer version.json on the default branch.
    Returns dict {'current', 'latest', 'repo', 'zip_url'} if an update is available, else None.
    """
    meta = load_meta()
    repo = (meta.get("github_repo") or "").strip().strip("/")
    if not repo or "/" not in repo:
        return None

    current_ver = meta.get("version", "1.0.0")
    for branch in ("main", "master"):
        url = f"https://raw.githubusercontent.com/{repo}/{branch}/version.json"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NutyAI-Updater"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                remote = json.loads(resp.read().decode("utf-8"))
            remote_ver = remote.get("version", "0.0.0")
            if _parse_ver(remote_ver) > _parse_ver(current_ver):
                return {
                    "current": current_ver,
                    "latest": remote_ver,
                    "repo": repo,
                    "zip_url": f"https://github.com/{repo}/archive/refs/heads/{branch}.zip",
                }
            return None
        except Exception:
            continue
    return None


def apply_update(update_info: dict, log: Callable[[str], None] = print) -> None:
    """Download updated source code from GitHub, replace app files, and sync new dependencies."""
    zip_url = update_info["zip_url"]
    old_pyproject = (APP_ROOT / "pyproject.toml").read_text(encoding="utf-8") if (APP_ROOT / "pyproject.toml").exists() else ""

    with tempfile.TemporaryDirectory(prefix="nuty_upd_") as tmp:
        tmp_dir = Path(tmp)
        zip_path = tmp_dir / "update.zip"

        log(f"Pobieranie aktualizacji v{update_info['latest']} z GitHuba...")
        req = urllib.request.Request(zip_url, headers={"User-Agent": "NutyAI-Updater"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            zip_path.write_bytes(resp.read())

        extract_dir = tmp_dir / "extracted"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        roots = [p for p in extract_dir.iterdir() if p.is_dir()]
        if not roots:
            raise RuntimeError("Pobrana paczka aktualizacji jest pusta.")
        src_root = roots[0]

        if not (src_root / "app").exists():
            raise RuntimeError("Paczka nie zawiera folderu 'app/'.")

        log("Podmienianie plików aplikacji...")
        dst_app = APP_ROOT / "app"
        if dst_app.exists():
            shutil.rmtree(dst_app)
        shutil.copytree(src_root / "app", dst_app)

        if (src_root / "assets").exists():
            dst_assets = APP_ROOT / "assets"
            if dst_assets.exists():
                shutil.rmtree(dst_assets)
            shutil.copytree(src_root / "assets", dst_assets)

        for fname in ("pyproject.toml", "version.json", "nuty.sh"):
            src_f = src_root / fname
            if src_f.exists():
                shutil.copy2(src_f, APP_ROOT / fname)
                if fname == "nuty.sh" and sys.platform != "win32":
                    try:
                        os.chmod(APP_ROOT / fname, 0o755)
                    except Exception:
                        pass

        # If dependencies changed, run local uv to install only new/missing packages
        new_pyproject = (APP_ROOT / "pyproject.toml").read_text(encoding="utf-8") if (APP_ROOT / "pyproject.toml").exists() else ""
        if new_pyproject != old_pyproject:
            uv_bin = APP_ROOT / "bin" / ("uv.exe" if sys.platform == "win32" else "uv")
            uv_cmd = str(uv_bin) if uv_bin.exists() else shutil.which("uv")
            if uv_cmd:
                log("Wykryto nowe zależności — instalowanie przez uv...")
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
                subprocess.run(
                    [uv_cmd, "pip", "install", "--no-cache", "--no-upgrade", "--python", sys.executable, "-e", str(APP_ROOT)],
                    capture_output=True,
                    text=True,
                    creationflags=flags,
                )
                subprocess.run(
                    [
                        uv_cmd, "pip", "install", "--no-cache", "--no-deps", "--python", sys.executable,
                        "transkun>=2.0.1", "basic-pitch", "muscriptor", "beat-this",
                        "https://github.com/haveyouwantto/piano-hand-assignment/archive/refs/heads/main.zip",
                        "https://github.com/xavriley/piano_transcription_inference/archive/refs/heads/master.zip",
                        "https://github.com/xavriley/hf_midi_transcription/archive/refs/heads/main.zip",
                        "https://github.com/xavriley/ADTOF-pytorch/archive/refs/heads/main.zip",
                    ],
                    capture_output=True,
                    text=True,
                    creationflags=flags,
                )

    log("Aktualizacja zakończona! Restartowanie aplikacji...")


def restart_app() -> None:
    """Restart the current Python GUI process cleanly."""
    python_exe = sys.executable
    main_py = str(APP_ROOT / "app" / "main.py")
    if sys.platform == "win32":
        subprocess.Popen([python_exe, main_py], cwd=str(APP_ROOT))
    else:
        os.execv(python_exe, [python_exe, main_py])
    sys.exit(0)
