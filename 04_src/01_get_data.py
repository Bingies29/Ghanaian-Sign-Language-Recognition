"""Fetch third-party code and data at run time. Nothing third-party is stored in the repository.

  --code      clone SPOTER and spoter-pose into 02_data/external/ and record the commit hashes
  --lexicon   download the GhSL Lexicon from Zenodo and check its md5 (published by Zenodo)
  --wlasl     download the WLASL100 pose release (asset names: CHECK on the release page first)

Run: python 04_src/01_get_data.py 03_configs/config.yaml --code --lexicon --wlasl
ASL Citizen: accept the Microsoft Research licence and download it yourself (Appendix A, A7).
"""
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, save_json, say  # noqa: E402

EXT = ROOT / "02_data" / "external"
RAW = ROOT / "02_data" / "raw"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clone(url, dest, commit):
    if not dest.exists():
        subprocess.run(["git", "clone", url, str(dest)], check=True)
    if commit:
        subprocess.run(["git", "-C", str(dest), "checkout", commit], check=True)
    return subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        say(f"Downloading {url}")
        urllib.request.urlretrieve(url, dest)
    return dest


def main():
    cfg = load_config()
    src = cfg["sources"]
    record = {}
    if "--code" in sys.argv:
        EXT.mkdir(parents=True, exist_ok=True)
        record["spoter_commit"] = clone(src["spoter_repo"], EXT / "spoter", src.get("spoter_commit"))
        record["spoter_pose_commit"] = clone(src["spoter_pose_repo"], EXT / "spoter-pose", src.get("spoter_pose_commit"))
        say(f"Pinned commits: {record}. Copy them into 01_audit/known_differences.md and the settings file.")
    if "--lexicon" in sys.argv:
        f = download(src["lexicon_url"], RAW / "GSL_openpose_data.zip")
        got = md5(f)
        record["lexicon_md5"] = got
        if got != src["lexicon_md5"]:
            sys.exit(f"Checksum mismatch for the lexicon: {got} vs {src['lexicon_md5']}. Delete the file and download again.")
        say("Lexicon checksum OK.")
    if "--wlasl" in sys.argv:
        for name in src["wlasl_assets"]:
            if name.startswith("CHECK"):
                sys.exit("Set the WLASL100 asset names in the settings file first (read them on the release page).")
            f = download(src["wlasl_release_base"] + name, RAW / "wlasl100" / name)
            record[f"sha256_{name}"] = sha256(f)
        say("WLASL100 poses downloaded. SHA-256 recorded (the release publishes no checksum).")
    if record:
        save_json(record, ROOT / "01_audit" / "fetch_record.json")
    else:
        say("Nothing selected. Use --code, --lexicon and/or --wlasl.")


if __name__ == "__main__":
    main()
