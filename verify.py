"""Verify the archived files without importing or executing notebook code."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "ASSET_MANIFEST.json").read_bytes())
files = manifest["files"]
if len(files) != manifest["asset_count"] or len({f["path"] for f in files}) != len(files):
    raise SystemExit("Invalid manifest count or duplicate path")
errors = []
for entry in files:
    path = root / entry["path"]
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        errors.append(entry["path"])
    elif hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        errors.append(entry["path"])
if errors:
    raise SystemExit("Missing or changed files: " + ", ".join(errors))
print(f"Verified {len(files)} files.")
