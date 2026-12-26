from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
suffix = ".exe" if platform.system() == "Windows" else ""
files = {
    "stemSeparation": out / f"coversmith-stem-separator{suffix}",
    "youtubeDownload": out / f"coversmith-yt-downloader{suffix}",
    "toneAnalysis": out / f"coversmith-tone-analyzer{suffix}",
}
manifest = {
    "runtimeVersion": "0.1.0",
    "protocolVersion": 1,
    "platform": platform.system().lower(),
    "architecture": platform.machine().lower(),
    "tools": {},
}
for feature, path in files.items():
    if not path.is_file():
        print(f"Skipping {feature}: {path.name} was not built", file=sys.stderr)
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["tools"][feature] = {"file": path.name, "version": "0.1.0", "sha256": digest}
(out / "runtime-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
