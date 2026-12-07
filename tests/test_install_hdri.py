"""Host tests for realm.assets.install_hdri: hdri.zip members land where find_hdri looks, renamed per task."""
from __future__ import annotations

import zipfile

from realm.assets import registry_fetch as bimanual
from realm.assets.install_hdri import main


def _archive(path):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("hdri/hdri_robot_base/stack_cubes/hdri_preview.png", b"\x89PNG base")
        z.writestr("hdri/hdri_wrist_cam/stack_cubes/hdri_preview.png", b"\x89PNG wrist")
        z.writestr("hdri/hdri_robot_base/pick_spoon/preview.JPG", b"jpeg")
        z.writestr("hdri/hdri_robot_base/stack_cubes/notes.txt", b"not an image")   # skipped: not an image
        z.writestr("hdri/other_variant/stack_cubes/hdri_preview.png", b"\x89PNG")   # skipped: unknown variant
        z.writestr("hdri/hdri_robot_base/flat.png", b"\x89PNG")                     # skipped: no task folder
        z.writestr("hdri/hdri_robot_base/stack_cubes/", b"")                        # a directory entry


def test_install_copies_and_renames_only_image_members(tmp_path, capsys):
    archive = tmp_path / "hdri.zip"
    _archive(archive)
    root = tmp_path / "bimanual"
    assert main([str(archive), "--root", str(root)]) == 0
    out = root / "assets" / "third_party" / "droid_hdri"
    assert sorted(p.name for p in out.iterdir()) == ["base__pick_spoon.jpg", "base__stack_cubes.png",
                                                     "wrist__stack_cubes.png"]
    assert (out / "base__stack_cubes.png").read_bytes() == b"\x89PNG base"
    assert (out / "wrist__stack_cubes.png").read_bytes() == b"\x89PNG wrist"
    assert "installed 3 panoramas" in capsys.readouterr().out


def test_installed_folder_is_one_find_hdri_searches():
    assert "droid_hdri" in bimanual.HDRI_FOLDERS
