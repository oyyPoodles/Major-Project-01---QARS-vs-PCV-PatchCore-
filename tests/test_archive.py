"""Dataset pack (local, read-only) -> stage (Colab) round trip."""

import json
import tarfile

import pytest

from conftest import write_img
from src.data.archive import MANIFEST, ROOT_DOCS, archive_name, pack_dataset, sha256_file, stage_archive


def _tree(root):
    for i in range(3):
        write_img(root / "widget" / f"train/good/{i:03d}.png", (16, 16), "RGB", 10 * i)
    write_img(root / "widget/test/crack/000.png", (16, 16), "RGB", 200)
    (root / "readme.txt").write_text("license")
    return root


def _snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_pack_is_read_only_and_stage_reproduces_tree(tmp_path):
    src = _tree(tmp_path / "Dataset")
    before = _snapshot(src)
    man = pack_dataset(src, tmp_path / "archives", [("mvtec_ad1", "widget")], log=lambda *_: None)
    assert _snapshot(src) == before                                  # source untouched
    name = archive_name("mvtec_ad1", "widget")
    entry = man["archives"][name]
    assert entry["n_files"] == 4 and entry["sha256"] == sha256_file(tmp_path / "archives" / name)
    assert json.loads((tmp_path / "archives" / MANIFEST).read_text())["archives"][name] == entry

    dest = tmp_path / "content" / "Dataset"
    markers = tmp_path / "content" / ".staged"
    for n, e in man["archives"].items():
        assert stage_archive(tmp_path / "archives" / n, e, dest, markers, log=lambda *_: None) == "staged"
    assert _snapshot(dest) == before                                 # identical bytes and layout
    assert not any(p.name.endswith(".json") for p in dest.rglob("*"))   # markers live outside
    again = stage_archive(tmp_path / "archives" / name, entry, dest, markers, log=lambda *_: None)
    assert again == "skipped"


def test_repack_skips_unchanged(tmp_path):
    src = _tree(tmp_path / "Dataset")
    msgs = []
    pack_dataset(src, tmp_path / "a", [("mvtec_ad1", "widget")], log=msgs.append)
    msgs.clear()
    pack_dataset(src, tmp_path / "a", [("mvtec_ad1", "widget")], log=msgs.append)
    assert all(m.startswith("skip") for m in msgs)


def test_stage_rejects_corrupt_archive(tmp_path):
    src = _tree(tmp_path / "Dataset")
    man = pack_dataset(src, tmp_path / "a", [("mvtec_ad1", "widget")], include_root_docs=False,
                       log=lambda *_: None)
    name = archive_name("mvtec_ad1", "widget")
    entry = {**man["archives"][name], "sha256": "0" * 64}
    with pytest.raises(RuntimeError, match="SHA-256"):
        stage_archive(tmp_path / "a" / name, entry, tmp_path / "d", tmp_path / "m", log=lambda *_: None)
    assert not (tmp_path / "d" / "widget").exists()


def test_stage_refuses_foreign_existing_folder(tmp_path):
    src = _tree(tmp_path / "Dataset")
    man = pack_dataset(src, tmp_path / "a", [("mvtec_ad1", "widget")], include_root_docs=False,
                       log=lambda *_: None)
    name = archive_name("mvtec_ad1", "widget")
    foreign = tmp_path / "d" / "widget"
    foreign.mkdir(parents=True)
    (foreign / "keep.txt").write_text("not ours")
    with pytest.raises(RuntimeError, match="not staged by this tool"):
        stage_archive(tmp_path / "a" / name, man["archives"][name], tmp_path / "d", tmp_path / "m",
                      log=lambda *_: None)
    assert (foreign / "keep.txt").read_text() == "not ours"


def test_stage_rejects_path_traversal(tmp_path):
    evil = tmp_path / "evil.tar"
    (tmp_path / "x.txt").write_text("x")
    with tarfile.open(evil, "w") as t:
        t.add(tmp_path / "x.txt", arcname="../escape.txt")
    entry = {"category": "evil", "n_files": 1, "sha256": sha256_file(evil)}
    with pytest.raises(RuntimeError, match="unsafe"):
        stage_archive(evil, entry, tmp_path / "d", tmp_path / "m", log=lambda *_: None)
    assert not (tmp_path / "escape.txt").exists()


def test_root_docs_constant():
    assert ROOT_DOCS.startswith("_")
