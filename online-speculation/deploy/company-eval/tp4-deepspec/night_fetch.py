"""Download and checksum only the evaluation scripts required by night.sh."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import re
import subprocess
import sys

rev = sys.argv[1]
if not re.fullmatch("[0-9a-f]{40}", rev):
    raise ValueError("full commit required")
prefix = "https://raw.githubusercontent.com/wangzili121/online-speculation/" + rev + "/online-speculation/deploy/company-eval/"
base = Path(__file__).resolve().parent
files = {
    "device_probe.py": "0a46d97494078b46da0cf0d3b78e00b6942873a7130e9c4ef977a670de8adbed",
    "tp4-deepspec/night.py": "40bb0a94bb1c25f9eb9b2f7d9041dc47563bf36621c80cbc03484c9fa44dd35e",
    "tp4-deepspec/night.sh": "164302b1ff7688404afe6fa2d2d627551e1f88ff562bee56615e090e2e20c3a6",
    "tp4-deepspec/test_night.py": "38b94f11f128a5f99c9a1ffb19bbef9372d9d2e3a57ae27572d9b54a81a16368",
    "tp4-deepspec/night_client.py": "8b22a96cfe4796df8806031764846d91dd3bab8a66190c12279459878984909f",
    "tp4-deepspec/newtpf_behavior.py": "5467ed1f9f99bc6d2a86079cfc4e995aaa6ca71fcfe062d9ebc48e0972865294",
    "tp4-deepspec/newtpf_phase1.py": "77bc38f80cdd0282ced84d0928a9c0a146d67a69425163bba7b690d054081b9d",
    "tp4-deepspec/newtpf_node7.py": "d14ab957f5a37e939411c3ab95a9d75f4fdcb9b7dc74a31a06c843c5609e7292",
    "tp4-deepspec/newtpf_plan.py": "70b755bbd2762344ff3aa0e36b29af12ea8bbd6b32d5663af9d3675e3400ef6d",
    "tp4-deepspec/newtpf_phase0.py": "7ce6980a89d6d33d0d58ab40792c9c3d4ceb2a90675b365e6250c9e6eb1d973d",
    "tp4-deepspec/newtpf_articles.py": "73d3a1b3d1379498aa228a30a55f2ba2461296a60e536972c94a0bda17fc9aa8",
    "tp4-deepspec/newtpf_blueprint.json": "857cb3c1077727f12c669065a7ee457fa7f7baad9aab258e13dc1ff3aeb7ec49",
    "tp4-deepspec/native_mtp.py": "6888803a3536d9264d62f83a6660276c7a218ac98af8faf6821ce2487ee2dcb0",
    "tp4-deepspec/blueprint.py": "5509bad5d9246e8503d6a1425bc40c684723ce725e101243896dc233a7ebe68a",
    "tp4-deepspec/blueprint-agentx.py": "66ca6878ecb7ff606c1a96f727a6fb9343c2fa5c3cb9609fa307eb4d91fadd04",
    "tp4-deepspec/agentx_capture.py": "127b20def0a4e977326cbfcc9d8f3904f03fa9a1809ae7b5cdb9a3535205b129",
    "tp4-deepspec/kv_audit.py": "2ff61ac029abd25aface7e017dba26f7927cb680dae45d767c1cc42689989d6d",
    "tp4-deepspec/core_profile.py": "72dbca849ef90474ff83f24a0750c4e65c42723b882a376d0d136f4fb50210ea",
    "tp4-deepspec/prepare.py": "b1284f433ca7a800a920edbeac34c51f74a7c88756c861738b1717386e3c1e22",
    "tp4-deepspec/bench.py": "e1d11dee8f520c571924c849d5eafef32d9459d880c35cf9d3343202d3caa05b",
    "tp4-deepspec/retake_baseline.py": "4595ec34e8e9548c76f3be03b5d1e401881a68e79cbf5f520869c0c4b8dcc071",
    "tp4-deepspec/reuse_orthrus.py": "8abe93863071decc427db7b8fd9c8c98e35dde8383bba80aa066b08243e1060e",
    "tp4-deepspec/ultimate_match.py": "68cf2fc520396b23558d1cbc6d546a85d77194b480158afa573cc52212918fc6",
    "tp4-deepspec/ultimate-fixtures.py": "d94b22321a3f406f5ff3d25d5249a0c6f477574fa3bbf2f7b6a6f07f16e83db1",
    "tp4-deepspec/cpu_layout.py": "71df93482cd6ef9b203f2582a7450262eec23d98abc274ebab33fbf8fa5358b8",
}


def fetch(name):
    dest = base / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    for src in [dest, *base.parent.glob("newtpf-phase1.*/" + name)]:
        if src.is_file() and hashlib.sha256(src.read_bytes()).hexdigest() == files[name]:
            if src != dest:
                dest.write_bytes(src.read_bytes())
            return
    subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "10", "--max-time", "60",
                    prefix + name, "-o", str(dest)], check=True)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != files[name]:
        raise ValueError("download checksum " + name)


with ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch, files))
subprocess.run(["bash", "-n", "night.sh"], cwd=base/"tp4-deepspec", check=True)
print("Verified", len(files), "files", rev[:10])
