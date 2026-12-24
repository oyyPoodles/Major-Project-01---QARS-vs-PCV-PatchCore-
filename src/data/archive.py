"""Package the dataset into per-category tar archives and stage them elsewhere.

Used to move the (read-only) local dataset to Google Drive and from Drive to the
Colab VM's local disk. The source dataset is only ever READ.

* :func:`pack_category` - <root>/<category>/** -> <out>/<benchmark>__<category>.tar
  (uncompressed: PNGs are already compressed), deterministic member order.
* :func:`stage_archive` - copy an archive to a scratch dir while hashing, verify
  SHA-256 and member count against the manifest, extract safely, and record a
  marker OUTSIDE the dataset tree (so dataset adapters never see extra files).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import time
from pathlib import Path
from typing import Optional

MANIFEST = "manifest.json"
ROOT_DOCS = "_root_docs"
CHUNK = 8 * 2 ** 20


def archive_name(benchmark: str, category: str) -> str:
    return f"{benchmark}__{category}.tar"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _files_under(root: Path, rel: Path) -> list[Path]:
    base = root / rel
    if base.is_file():
        return [rel]
    return sorted(p.relative_to(root) for p in base.rglob("*") if p.is_file())


def pack_paths(root: Path, rels: list[Path], out_path: Path) -> dict:
    files = [f for r in rels for f in _files_under(root, r)]
    tmp = out_path.with_suffix(".tar.partial")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
        for f in files:
            info = tar.gettarinfo(str(root / f), arcname=f.as_posix())
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            with open(root / f, "rb") as fh:
                tar.addfile(info, fh)
    tmp.replace(out_path)
    return {"n_files": len(files), "source_bytes": int(sum((root / f).stat().st_size for f in files)),
            "archive_bytes": out_path.stat().st_size, "sha256": sha256_file(out_path)}


def pack_dataset(root: Path, out_dir: Path, selection: list[tuple[str, str]],
                 include_root_docs: bool = True, log=print) -> dict:
    """Pack each (benchmark, category); skip archives that already match the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / MANIFEST
    manifest = json.loads(man_path.read_text()) if man_path.is_file() else {"archives": {}}
    manifest.update({"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source_root": str(root)})
    jobs = [(b, c, [Path(c)]) for b, c in selection]
    if include_root_docs:
        docs = [Path(p.name) for p in sorted(root.iterdir()) if p.is_file()]
        if docs:
            jobs.append(("root", ROOT_DOCS, docs))
    for bench, cat, rels in jobs:
        name = archive_name(bench, cat)
        out = out_dir / name
        n_now = sum(len(_files_under(root, r)) for r in rels)
        prev = manifest["archives"].get(name)
        if prev and out.is_file() and prev["n_files"] == n_now and out.stat().st_size == prev["archive_bytes"]:
            log(f"skip {name}: up to date")
            continue
        log(f"packing {name} ({n_now} files)")
        manifest["archives"][name] = {"benchmark": bench, "category": cat, **pack_paths(root, rels, out)}
        man_path.write_text(json.dumps(manifest, indent=2))
    man_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def _safe_members(tar: tarfile.TarFile, dest: Path):
    dest = dest.resolve()
    for m in tar.getmembers():
        target = (dest / m.name).resolve()
        if not (m.isfile() or m.isdir()) or (target != dest and dest not in target.parents):
            raise RuntimeError(f"unsafe archive member: {m.name}")
        yield m


def stage_archive(archive: Path, entry: dict, dest_root: Path, marker_dir: Path,
                  scratch: Optional[Path] = None, log=print) -> str:
    """Stage one archive into dest_root. Returns 'skipped' or 'staged'."""
    marker = marker_dir / f"{archive.name}.json"
    if marker.is_file() and json.loads(marker.read_text()).get("sha256") == entry["sha256"]:
        log(f"skip {archive.name}: already staged and verified")
        return "skipped"
    scratch = scratch or dest_root.parent / "_staging_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    local = scratch / archive.name
    h = hashlib.sha256()
    t0 = time.perf_counter()
    with open(archive, "rb") as src, open(local, "wb") as dst:      # one sequential read of Drive
        while chunk := src.read(CHUNK):
            h.update(chunk)
            dst.write(chunk)
    if h.hexdigest() != entry["sha256"]:
        local.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {archive.name}: archive corrupted or changed")
    if entry["category"] != ROOT_DOCS:
        existing = dest_root / entry["category"]
        if existing.exists():
            if not marker.is_file() and not (marker_dir / f"{archive.name}.inprogress").is_file():
                local.unlink(missing_ok=True)
                raise RuntimeError(f"{existing} exists but was not staged by this tool; refusing to touch it")
            shutil.rmtree(existing)                 # stale copy previously staged by this tool
    marker_dir.mkdir(parents=True, exist_ok=True)
    (marker_dir / f"{archive.name}.inprogress").write_text("")
    dest_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(local) as tar:
        members = list(_safe_members(tar, dest_root))
        n = sum(1 for m in members if m.isfile())
        if n != entry["n_files"]:
            raise RuntimeError(f"{archive.name}: {n} files in archive, manifest says {entry['n_files']}")
        tar.extractall(dest_root, members=members)
    local.unlink()
    (marker_dir / f"{archive.name}.inprogress").unlink(missing_ok=True)
    marker.write_text(json.dumps({**entry, "staged_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                  "seconds": round(time.perf_counter() - t0, 1)}))
    log(f"staged {archive.name}: {n} files in {time.perf_counter() - t0:.0f}s")
    return "staged"
