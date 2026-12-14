"""Prepare the pinned OpenCEM inputs. The source database is bundled losslessly."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parent

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "solar-aware-gpu-training"})
    with urllib.request.urlopen(req, timeout=90) as response:
        return response.read()

def prepare():
    pv = ROOT / "pv"
    for spec in json.loads((pv / "upstream_manifest.json").read_text()):
        target = pv / Path(spec["path"]).relative_to("src")
        if target.exists():
            content = target.read_bytes()
        else:
            url = "https://api.github.com/repos/OpenCEM-platform/opencem_simulator/git/blobs/" + spec["git_blob_sha1"]
            content = base64.b64decode(json.loads(fetch(url))["content"])
        sha = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        if sha != spec["git_blob_sha1"]:
            raise ValueError(f"OpenCEM source mismatch: {target.name}")
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(content)
    db = pv / "opencem_pv/data/opencem_pv.sqlite"
    if not db.exists():
        tmp = db.with_suffix(".partial")
        with gzip.open(str(db)+".gz", "rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp.replace(db)
    expected = json.loads((ROOT/"training_intensity/protocol.json").read_text())["pv_database_sha256"]
    if hashlib.sha256(db.read_bytes()).hexdigest() != expected:
        raise ValueError("PV database checksum mismatch")
    photo = ROOT / "energy_sourcing/opencem-campus.jpg"
    original = "https://tongxin.me/opencem/assets/images/physical_2.jpg"
    if photo.exists():
        data = photo.read_bytes()
    else:
        data = fetch(original)
    if hashlib.sha256(data).hexdigest() != "b9e7b6185eb128ae104661db7eddd5d193e8817a56c34982f39bab6b5f2f038c":
        raise ValueError("OpenCEM rooftop photograph checksum mismatch")
    photo.write_bytes(data)

if __name__ == "__main__":
    prepare()
