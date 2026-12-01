import json

from prepare import main


def test_manifest_keeps_exact_duplicates_out_of_other_splits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "flower_photos"
    root.mkdir(parents=True)
    (root / "LICENSE.txt").touch()
    (root.parent / "flowers.tgz").touch()
    for label in ("daisy", "dandelion", "roses", "sunflowers", "tulips"):
        folder = root / label
        folder.mkdir()
        for index in range(10):
            (folder / f"{index}.jpg").write_bytes(f"{label}:{index}".encode())
    (root / "daisy" / "duplicate.jpg").write_bytes(b"daisy:0")
    main()
    manifest = json.loads((root.parent / "manifest.json").read_text())
    assert len(manifest["classes"]) == 5
    assert [len(group) for group in manifest["splits"].values()] == [35, 5, 10]
