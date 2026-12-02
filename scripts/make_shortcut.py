"""Create 'OW Aim Analysis' shortcuts on the Desktop and in the Start menu.

Usage:  .venv\\Scripts\\python.exe scripts\\make_shortcut.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_icon() -> Path:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from ow_aim.gui import theme

    out = ROOT / "assets" / "app.ico"
    out.parent.mkdir(exist_ok=True)
    theme.app_icon().pixmap(256, 256).save(str(out), "ICO")
    del app
    return out


def main() -> int:
    target = ROOT / ".venv" / "Scripts" / "ow-aim.exe"
    if not target.exists():
        print(f"{target} 가 없어요. 먼저 `pip install -e .` 를 실행해 주세요.")
        return 1
    icon = make_icon()
    ps = f"""
$ws = New-Object -ComObject WScript.Shell
foreach ($dir in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {{
  $lnk = $ws.CreateShortcut((Join-Path $dir 'OW Aim Analysis.lnk'))
  $lnk.TargetPath = '{target}'
  $lnk.WorkingDirectory = '{ROOT}'
  $lnk.IconLocation = '{icon}'
  $lnk.Description = 'Overwatch aim analysis (recorded files only)'
  $lnk.Save()
  Write-Output ('created: ' + (Join-Path $dir 'OW Aim Analysis.lnk'))
}}
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
