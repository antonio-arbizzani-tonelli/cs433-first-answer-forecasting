"""The data archive: the learner-level files from which every step, table and figure is rebuilt
(Data, section 8), in one zip file with its SHA-256. It is shared only with readers who have
signed Scholé's research NDA (Data, section 8).

  python data_archive.py make
    packs the files of Scholé's delivery that step 1 reads with their terms of use, the prepared
    tables, the text vectors, the forecasts of every step, the trained models and the large language
    model's runs of data/ into data/first_answers_data.zip, and writes its size and SHA-256 to
    data_archive.json;
  python data_archive.py fetch [URL or file]
    downloads the archive (from the address in data_archive.json when none is given), checks its
    SHA-256 and unpacks it into data/.

The keys of the encrypted GPU files are never in the archive."""

import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

from forecasting import paths

ARCHIVE = paths.DATA / "first_answers_data.zip"
RECORD = paths.REPOSITORY / "data_archive.json"
FOLDERS = (paths.PREPARED, paths.TEXT_VECTORS, paths.FORECASTS, paths.TRAINED_MODELS,
           paths.GPU_EXCHANGE / "large_language_model_runs")
# The delivery's files that step 1 reads, and the delivery's own description and terms of use.
DELIVERY_FILES = ("README.md", "DATA_CARD.md", "DATA_DICTIONARY.md", "prod/activities.jsonl",
                  "prod/generations.csv", "prod/rounds.csv", "prod/curricula.csv", "prod/templates.csv")
ALREADY_COMPRESSED = {".gz", ".zip", ".bin", ".npz", ".png"}


def sha256(path):
    """The SHA-256 of a file, read in chunks of 1 MB."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make(target=ARCHIVE):
    """The same files give the same bytes: names in order, one fixed time stamp, and files already
    compressed stored as they are."""
    folders = sorted(path for folder in FOLDERS if folder.exists() for path in folder.rglob("*") if path.is_file())
    files = sorted([*(paths.RAW_DELIVERY / name for name in DELIVERY_FILES), *folders])
    with zipfile.ZipFile(target, "w") as archive:
        for path in files:
            entry = zipfile.ZipInfo(path.relative_to(paths.DATA).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_STORED if path.suffix in ALREADY_COMPRESSED else zipfile.ZIP_DEFLATED
            archive.writestr(entry, path.read_bytes())
    return {"file": target.name, "files": len(files), "bytes": target.stat().st_size, "sha256": sha256(target)}


def fetch(source):
    """Download the archive (or take a local copy), check its SHA-256 against data_archive.json and
    unpack it into data/."""
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    source = source or record["url"]
    if not source:
        sys.exit("data_archive.json has no address yet: give the archive's URL or a local copy.")
    archive = Path(source)
    if source.startswith(("http://", "https://")):
        archive = ARCHIVE
        archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {record['bytes'] / 1e6:.0f} MB from {source}")
        urllib.request.urlretrieve(source, archive)
    if sha256(archive) != record["sha256"]:
        sys.exit(f"{archive} does not have the SHA-256 of data_archive.json: it is not the archive of this study.")
    with zipfile.ZipFile(archive) as files:
        files.extractall(paths.DATA)
    print(f"Checked and unpacked {record['files']} files into {paths.DATA}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "make":
        record = json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.exists() else {"url": ""}
        RECORD.write_text(json.dumps({"url": record["url"], **make()}, indent=1) + "\n", encoding="utf-8")
    elif command == "fetch":
        fetch(sys.argv[2] if len(sys.argv) > 2 else "")
    else:
        sys.exit("Usage: data_archive.py make | fetch [URL or file]")
