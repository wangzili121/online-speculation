"""Download and checksum only the evaluation scripts required by night.sh."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import re
import subprocess
import sys

if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--article"):
    raise ValueError("Expected full commit and optional --article")
rev = sys.argv[1]
if not re.fullmatch("[0-9a-f]{40}", rev):
    raise ValueError("full commit required")
prefix = "https://raw.githubusercontent.com/wangzili121/online-speculation/" + rev + "/online-speculation/deploy/company-eval/"
base = Path(__file__).resolve().parent
files = {
    "device_probe.py": "0a46d97494078b46da0cf0d3b78e00b6942873a7130e9c4ef977a670de8adbed",
    "tp4-deepspec/night.py": "c40f8f307948c2db7c07603fa0ac6777931daaec03c81cb016dd090267fb50de",
    "tp4-deepspec/night.sh": "131e5c13b14378fae539422ea5abf5a6e8a70d1bde97670f4dd93edad3259718",
    "tp4-deepspec/test_night.py": "305b894d6081a97a1d78a323bc032da87e454a3c72652397e75f4976c2d23cc2",
    "tp4-deepspec/night_client.py": "8b2a148aee75af8a9fc8472b5a1361f9331723966fdb50b128f3ecc0e7aaff1b",
    "tp4-deepspec/newtpf_behavior.py": "970858b57c20531f89e790a79ecfcb590db4eafe42e6f3f55bedda3598b69c28",
    "tp4-deepspec/newtpf_phase1.py": "b7f374444a2c0f5017b6b3d315606e640462bdb3ae52190c79795ab16b5fbfea",
    "tp4-deepspec/newtpf_node7.py": "52b2e6c42ed47d12d16f1a1b6b79807a9930a6d82d9443dfc2a95db564cfca7b",
    "tp4-deepspec/newtpf_plan.py": "70b755bbd2762344ff3aa0e36b29af12ea8bbd6b32d5663af9d3675e3400ef6d",
    "tp4-deepspec/newtpf_phase0.py": "1f651dcb9290b06585194c3ce323ff3f3a0025b071aff5d7e87ce91d6abb2c46",
    "tp4-deepspec/newtpf_articles.py": "6c142f9c8e2f9a790b1b69e5248a9ea271042fe36d79b0874fdb9f2e35f52916",
    "tp4-deepspec/newtpf_blueprint.json": "857cb3c1077727f12c669065a7ee457fa7f7baad9aab258e13dc1ff3aeb7ec49",
    "tp4-deepspec/native_mtp.py": "6888803a3536d9264d62f83a6660276c7a218ac98af8faf6821ce2487ee2dcb0",
    "tp4-deepspec/blueprint.py": "5509bad5d9246e8503d6a1425bc40c684723ce725e101243896dc233a7ebe68a",
    "tp4-deepspec/blueprint-agentx.py": "66ca6878ecb7ff606c1a96f727a6fb9343c2fa5c3cb9609fa307eb4d91fadd04",
    "tp4-deepspec/agentx_capture.py": "127b20def0a4e977326cbfcc9d8f3904f03fa9a1809ae7b5cdb9a3535205b129",
    "tp4-deepspec/kv_audit.py": "2ff61ac029abd25aface7e017dba26f7927cb680dae45d767c1cc42689989d6d",
    "tp4-deepspec/core_profile.py": "72dbca849ef90474ff83f24a0750c4e65c42723b882a376d0d136f4fb50210ea",
    "tp4-deepspec/prepare.py": "b1284f433ca7a800a920edbeac34c51f74a7c88756c861738b1717386e3c1e22",
    "tp4-deepspec/bench.py": "dc2b08142ae377278a7a0230e8ce7238abe443035507a2915df0ef0a676fb7f1",
    "tp4-deepspec/retake_baseline.py": "4595ec34e8e9548c76f3be03b5d1e401881a68e79cbf5f520869c0c4b8dcc071",
    "tp4-deepspec/reuse_orthrus.py": "8abe93863071decc427db7b8fd9c8c98e35dde8383bba80aa066b08243e1060e",
    "tp4-deepspec/ultimate_match.py": "68cf2fc520396b23558d1cbc6d546a85d77194b480158afa573cc52212918fc6",
    "tp4-deepspec/ultimate-fixtures.py": "d94b22321a3f406f5ff3d25d5249a0c6f477574fa3bbf2f7b6a6f07f16e83db1",
    "tp4-deepspec/cpu_layout.py": "71df93482cd6ef9b203f2582a7450262eec23d98abc274ebab33fbf8fa5358b8",
    "tp4-deepspec/eval_runtime.py": "1e4e51a3cc03fabd056391a44564ca84b7ef6ead7a2567d3f60b05f5242e8879",
    "tp4-deepspec/test_article_night.py": "99b868ab4ffa42e968f1ebfb707888f719ad4febebe80b743f10e9b6c98a6e43",
    "tp4-deepspec/article_night.py": "59331811520b2f6a97796710e9cf5a648d38a4fca46b499c15dddb5a855d4d84",
    "tp4-deepspec/article_night.sh": "92eea3ef3bbc55d01a2be99dd4e68533f9d8a3d4253d14feebabf16f96761671",
    "tp4-deepspec/ultimate-compat.py": "fbd9b17aafc0148c511a884359a3322091cd033750ad9992c0bfccb1aacd8e0b",
    "tp4-deepspec/agentx-scheduler-metrics.py": "3eb6b7f8c5eaa4889d17c254968243cf4ca2adb2e798c53060848c3f5c465660",
    "tp4-deepspec/pins.sh": "f6b303fe57b29069d5dd0d454a223672d2187003c66d944efdebd83d1ef70b0f",
    "tp4-deepspec/prepare-head.sh": "f67c8aabe3d83cca9ab775ca4e58721088c28e261cf17ada6776b0c496446dc7",
    "tp4-deepspec/setup.sh": "8973e8e98a1bdecb405c6cc1c14ecbd48adc15d717b6c8d6ed7f03557022a540",
    "tp4-deepspec/newtpf_node8.py": "f8e87665903d7f2ee88f44aca3bf3d59174ef403256fe1536b5120698d25413c",
    "convert_head.py": "b588690d283644ae26576514b5bc4bf014bff1c7d0327950c6499263c3e11882",
    "modelscope-shards.json": "bb0a065a9796470ab80a508db3d4b5346b1a3072ad4f8d854f9fc9f966033f31",
    "depth-study/model_view.py": "c222bd7d7c9314711ea0ce7c4115932a86b1558f9713cf9cf762c698e2131cf8",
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


scripts = ("night.sh", "article_night.sh")
if sys.argv[2:] == ["--article"]:
    names = ("article_night.py", "article_night.sh", "eval_runtime.py", "newtpf_articles.py",
             "newtpf_node7.py", "newtpf_phase0.py", "newtpf_phase1.py", "newtpf_plan.py",
             "native_mtp.py", "cpu_layout.py", "ultimate-compat.py", "agentx-scheduler-metrics.py")
    files = {"tp4-deepspec/" + name: files["tp4-deepspec/" + name] for name in names}
    scripts = ("article_night.sh",)
with ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch, files))
for script in scripts:
    subprocess.run(["bash", "-n", script], cwd=base/"tp4-deepspec", check=True)
print("Verified", len(files), "files", rev[:10])
