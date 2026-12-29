"""Fetch the photos of the selected launches: `python -m coldstitch.fetch_images`.

The competition API serves photos one by one and rate-limits after a few hundred. This uses a single Kaggle archive
holding the same photos at 224x224, the input size of the encoder. Accept the competition rules first.
"""

import argparse
import logging
import zipfile
from pathlib import Path

import yaml

from .embeddings import image_path
from .pipeline import prepare

ARCHIVE = "tbierhance/hm-fashion-images-squared-224"
log = logging.getLogger("coldstitch")


def extract(archive, root, article_ids) -> int:
    """Unpack only the requested photos. Returns how many exist in the archive."""
    found = 0
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        for a in article_ids:
            name = f"images_224x224/{a[:3]}/{a}.jpg"
            if name in names:
                target = image_path(root, a)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
                found += 1
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(cfg["image_root"])
    archive = root / f"{ARCHIVE.split('/')[1]}.zip"
    if not archive.exists():
        from kaggle import api

        api.dataset_download_files(ARCHIVE, path=root, quiet=True)
    ids = prepare(cfg)[0].article_id.tolist()
    log.info("%d photos for %d launches", extract(archive, root, ids), len(ids))


if __name__ == "__main__":
    main()
