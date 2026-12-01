import hashlib
import json
import random
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

DATA = Path("data")
URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
SPLITS = ("train", "validation", "test")


def main():
    DATA.mkdir(exist_ok=True)
    archive = DATA / "flowers.tgz"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        urlretrieve(URL, partial)
        partial.replace(archive)
    root = DATA / "flower_photos"
    if not (root / "LICENSE.txt").exists():
        with tarfile.open(archive) as source:
            source.extractall(DATA, filter="data")
    rng = random.Random(42)
    counts = {}
    manifest = {split: [] for split in SPLITS}
    known = set()
    classes = sorted(folder.name for folder in root.iterdir() if folder.is_dir())
    if not 5 <= len(classes) <= 10:
        raise ValueError(f"Unexpected flower classes: {classes}")
    for index, name in enumerate(classes):
        files = sorted((root / name).glob("*.jpg"))
        distinct = []
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).digest()
            if digest not in known:
                known.add(digest)
                distinct.append(path)
        rng.shuffle(distinct)
        end_train = int(len(distinct) * 0.7)
        end_validation = int(len(distinct) * 0.85)
        groups = (distinct[:end_train], distinct[end_train:end_validation], distinct[end_validation:])
        counts[name] = dict(source=len(files))
        for split, group in zip(SPLITS, groups):
            counts[name][split] = len(group)
            manifest[split].extend((path.as_posix(), index) for path in group)
    (DATA / "manifest.json").write_text(json.dumps(dict(classes=classes, splits=manifest)), encoding="utf-8")
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    (reports / "dataset.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
