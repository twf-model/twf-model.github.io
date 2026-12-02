from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


def main() -> int:
    project_root = Path(__file__).resolve().parent
    chunks_root = Path(sys.argv[1]) if len(sys.argv) > 1 else (project_root / "chunks")
    out_root = project_root / "docs" / "maps"

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest_files = sorted(chunks_root.rglob("manifest.json"))
    if not manifest_files:
        print(f"ERROR: No chunk manifest.json files found under {chunks_root}", file=sys.stderr)
        return 1

    base_meta: Dict[str, Any] = {}
    frames_by_hour: Dict[int, Dict[str, Any]] = {}

    for mf in manifest_files:
        chunk_dir = mf.parent
        data = json.loads(mf.read_text(encoding="utf-8"))
        if not base_meta:
            base_meta = {k: v for k, v in data.items() if k != "frames"}

        # Copy all PNG files preserving <domain>/<layer>/fHHH.png structure
        for png in chunk_dir.rglob("*.png"):
            rel = png.relative_to(chunk_dir)
            dest = out_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(png, dest)

        for frame in data.get("frames", []):
            frames_by_hour[int(frame["hour"])] = frame

    sorted_frames: List[Dict[str, Any]] = [
        frames_by_hour[h] for h in sorted(frames_by_hour.keys())
    ]

    merged = {
        **base_meta,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "max_hour": sorted_frames[-1]["hour"] if sorted_frames else 0,
        "frames": sorted_frames,
    }
    out_manifest = out_root / "manifest.json"
    out_manifest.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Merged {len(manifest_files)} chunks -> {len(sorted_frames)} frames in {out_manifest}")

    # Optional: copy parallel Turkey & 3 Seas Tepki AB Radar output into docs/radar
    radar_manifests = sorted(chunks_root.rglob("radar_manifest.json"))
    if radar_manifests:
        radar_src = radar_manifests[0].parent
        radar_dest = project_root / "docs" / "radar"
        if radar_dest.exists():
            shutil.rmtree(radar_dest)
        shutil.copytree(radar_src, radar_dest)
        print(f"Copied AB Radar output -> {radar_dest}")

        # Move bundled Gerçek Güncelleme update out of radar into docs/gercek
        gercek_src = radar_dest / "gercek_bundle"
        if gercek_src.exists():
            gercek_dest = project_root / "docs" / "gercek"
            if gercek_dest.exists():
                shutil.rmtree(gercek_dest)
            shutil.move(str(gercek_src), str(gercek_dest))
            gm = gercek_dest / "gercek_manifest.json"
            if gm.exists():
                gm.replace(gercek_dest / "manifest.json")
            print(f"Updated Gerçek Güncelleme -> {gercek_dest}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
