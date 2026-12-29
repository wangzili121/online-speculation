"""Download and checksum only the evaluation scripts required by night.sh."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import re
import subprocess
import sys

if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in ("--article", "--hot", "--c64")):
    raise ValueError("Expected full commit and optional --article, --hot or --c64")
rev = sys.argv[1]
if not re.fullmatch("[0-9a-f]{40}", rev):
    raise ValueError("full commit required")
prefix = "https://raw.githubusercontent.com/wangzili121/online-speculation/" + rev + "/online-speculation/deploy/company-eval/"
base = Path(__file__).resolve().parent
files = {
    "prepare_data.py": "8a2f1f5e99d99b8bca87d1140cb081705ae2c4124481f25beecdf58be8151889",
    "tp4-deepspec/download-long.sh": "ebd8af829d19bd9f35b5f94e113b846eaa8e791eff4f4cfd2bfdb82a3c27a3b5",
    "tp4-deepspec/long-sources.tsv": "125f9344f7b70e2fcb37017dba4710dfd23cafcef3cceab1dd2316e8ec2f1528",
    "tp4-deepspec/long_fixture.py": "0bf21e8c24c484f7363e68078da506339ac69076a40b03f450856b9e910268b1",
    "tp4-deepspec/c64_probe.py": "4d9e793682ec85854781caadfe8f01831c9b023dae4573a929d958d00f5ab2d5",
    "tp4-deepspec/c64_monitor.py": "08f836fd1a57ba5bc08f1e3ddde8451754319fab843c2ce3ec323e4dbde228d1",
    "tp4-deepspec/c64_data.py": "8cc8b0cd35dcd70438f306e4ee369c842c36e8f719b07c195cb31a65d105ca6b",
    "tp4-deepspec/c64.py": "752f3827576b157df1dabe1ff59b31a7a71078655b47c23a63cbb43e8e295a4a",
    "device_probe.py": "0a46d97494078b46da0cf0d3b78e00b6942873a7130e9c4ef977a670de8adbed",
    "tp4-deepspec/night.py": "e95fcbf5f81c5a6e2605db5ee72dd6b22ad1b1aa5220cca24716bea767c790c7",
    "tp4-deepspec/night.sh": "131e5c13b14378fae539422ea5abf5a6e8a70d1bde97670f4dd93edad3259718",
    "tp4-deepspec/test_night.py": "286c6715e00aa1f68b593b5bec34a40d3caa84922da71d1631b47b850bb07064",
    "tp4-deepspec/night_client.py": "fe3b77419049e3c23dd713a407ab0c0a67288ddfe428723c4bec171d913c73e9",
    "tp4-deepspec/newtpf_behavior.py": "8bd965b39db6bdd8f88d0dd5e82ed30942a9bb6ed4c3941bb6dd54143c8dbe5e",
    "tp4-deepspec/newtpf_phase1.py": "1cab9385050b83c7b8d68043639d75ae10a2198127bc83f37eac0ba8899cdbce",
    "tp4-deepspec/newtpf_node7.py": "90200f81407ea4ca6f4574385372750007c9fe11b5133779ad7fcd1ae6e65980",
    "tp4-deepspec/newtpf_plan.py": "60c57abe0e44f968d1cc2746ab63c8b23f0a0c083f03f0b0067774b809e90c29",
    "tp4-deepspec/newtpf_phase0.py": "d1a8480a8befa94096feee934756d17dccf8a2b81ec4e561c2fd0d1d5e31d9d3",
    "tp4-deepspec/newtpf_articles.py": "6c142f9c8e2f9a790b1b69e5248a9ea271042fe36d79b0874fdb9f2e35f52916",
    "tp4-deepspec/newtpf_blueprint.json": "857cb3c1077727f12c669065a7ee457fa7f7baad9aab258e13dc1ff3aeb7ec49",
    "tp4-deepspec/native_mtp.py": "6888803a3536d9264d62f83a6660276c7a218ac98af8faf6821ce2487ee2dcb0",
    "tp4-deepspec/blueprint.py": "d3526035c6b1c0928d9731764561df915f9989b0a3917258eaf7d03760ab803f",
    "tp4-deepspec/blueprint-agentx.py": "918241817a68d21d677afda4d5e76a7566dabc4b2d696df1e66d0322aa1b8bca",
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
    "tp4-deepspec/eval_runtime.py": "81f77c0f2c549f2e187e58212c2e228c38dfe5d8e2a1ded2c819f3c3412fd38e",
    "tp4-deepspec/test_article_night.py": "357a5a11d11314410b34e4110f8493db25fdee35b338ef361c89d74c598b5c7f",
    "tp4-deepspec/article_night.py": "a7fe8e006484661fbb602e1b495acd4cafd53f8e80e161e4243abb1fc68ec132",
    "tp4-deepspec/article_night.sh": "39d750cddebcc2c26c24703828290484bb57867bc75edf5a219a50827e5a630c",
    "tp4-deepspec/ultimate-compat.py": "12f639ff9d0177b809b27db2f05409c96fad21c9f010783c8600dcaca48ae72f",
    "tp4-deepspec/agentx-scheduler-metrics.py": "3eb6b7f8c5eaa4889d17c254968243cf4ca2adb2e798c53060848c3f5c465660",
    "tp4-deepspec/pins.sh": "f6b303fe57b29069d5dd0d454a223672d2187003c66d944efdebd83d1ef70b0f",
    "tp4-deepspec/prepare-head.sh": "5e6d3e4cdcb002640a8256253cec02b100eac19d7ad1c3ccd69af98112e24cdd",
    "tp4-deepspec/setup.sh": "8973e8e98a1bdecb405c6cc1c14ecbd48adc15d717b6c8d6ed7f03557022a540",
    "tp4-deepspec/newtpf_node8.py": "6f6f1ea0f81f5537bfa095c9a10ed4cfdea0f1170b2b9eaa123b2c7a0fc5348a",
    "convert_head.py": "856c9b17abc843cb5d817b9ec99b182b1300d79ffef7594f494bffb560c6470d",
    "modelscope-shards.json": "bb0a065a9796470ab80a508db3d4b5346b1a3072ad4f8d854f9fc9f966033f31",
    "depth-study/model_view.py": "c222bd7d7c9314711ea0ce7c4115932a86b1558f9713cf9cf762c698e2131cf8",
    "tp4-deepspec/clean_v2.py": "644fc63b2a7650b4abc1ae3b40700df4f5be8a026ab906a2ca89b408c8205d9d",
    "tp4-deepspec/relay.py": "794e0cea9ed9954414615846ee1a554fd6f60471f137a2f59c6f03ecf5dc142d",
    "tp4-deepspec/test_relay.py": "d92c5961aba69c296385cba79f4f344c9d48ab9b6140da449064cf4e0c9d8c7b",
    "tp4-deepspec/stop_legacy.py": "bf2eb114cb4b2b5b4d40487d39383f35a2e5634b3961c7d30413a535d5024ab7",
    "tp4-deepspec/v3_status.py": "c8c20031e7d3b8629f7e431f7c7e82591264c4e835b059520771312c483b0937",
    "tp4-deepspec/v3_hot.py": "ebe415a15ac3af58062b042457e1603f69f0d7f589087f244c8f6d69015543b4",
    "tp4-deepspec/s4_repair.py": "a0da4d32aae364f4279e7ef68f5247e600c6adafeaf1cc285149ff080eb8afe8",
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
             "native_mtp.py", "cpu_layout.py", "ultimate-compat.py", "agentx-scheduler-metrics.py", "clean_v2.py")
    files = {"tp4-deepspec/" + name: files["tp4-deepspec/" + name] for name in names}
    scripts = ("article_night.sh",)
elif sys.argv[2:] == ["--c64"]:
    names = ("c64.py", "c64_data.py", "c64_monitor.py", "long_fixture.py", "long-sources.tsv",
             "download-long.sh", "prepare.py", "night.py", "night_client.py", "v3_hot.py",
             "newtpf_node7.py", "newtpf_phase0.py", "newtpf_phase1.py", "newtpf_plan.py",
             "newtpf_articles.py", "native_mtp.py", "eval_runtime.py", "cpu_layout.py",
             "article_night.py", "clean_v2.py", "ultimate-compat.py", "ultimate-fixtures.py",
             "blueprint.py", "blueprint-agentx.py", "agentx_capture.py", "kv_audit.py", "bench.py",
             "core_profile.py", "ultimate_match.py", "reuse_orthrus.py", "retake_baseline.py", "newtpf_blueprint.json")
    wanted = {"tp4-deepspec/" + name for name in names} | {"device_probe.py", "prepare_data.py"}
    files = {name: files[name] for name in sorted(wanted)}
    scripts = ("download-long.sh",)
elif sys.argv[2:] == ["--hot"]:
    name = "tp4-deepspec/v3_hot.py"
    files = {name: files[name]}
    scripts = ()
with ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch, files))
for script in scripts:
    subprocess.run(["bash", "-n", script], cwd=base/"tp4-deepspec", check=True)
print("Verified", len(files), "files", rev[:10])
