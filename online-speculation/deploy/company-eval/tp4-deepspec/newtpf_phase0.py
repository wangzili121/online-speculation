"""Prepare the isolated node7 campaign. No model server or benchmark is started."""
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.request import ProxyHandler, build_opener

WORK = Path("/workspace/models/wangzili/orthrus-eval-work")
RESULTS = WORK / "results"
BACKUP = WORK / "results-backup-20261226-pre-newtpf"
RUN = RESULTS / "eval-newtpf-20261226"
OLD = RESULTS / "tp4-agentx-8688d83-fixed32.spXTHX"
SERVICE = OLD / "formal-c32/orthrus-run"
CELL = SERVICE / "orthrus/c32"
HEAD = WORK.parent / "best_tpf_draft"
STATE = WORK / "tp4-deepspec"
ORTHRUS = "8688d8337de4c776bf4818ff343775e0ffd3b249"
MTP3 = "27b5d34e7ba4cc5dcc472c8e8fd0e436c82d43bf"
BLUEPRINT = "65939dbfc4f864f52302090d8b4bbae0ef393a91"
RESIDENT_CONTAINERS = {
    "/dsv4-flash-1p1d-dp1tp8-dp1tp8-20261124-070141",
    "/dsv4-flash-1p1d-dp1tp8-dp1tp8-20261124-070141-proxy",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def containers():
    ids = command("docker", "ps", "-q").split()
    if not ids:
        return [], [], []
    clients, servers, other = [], [], []
    for item in json.loads(command("docker", "inspect", *ids)):
        labels = item["Config"].get("Labels") or {}
        mounts = {m["Source"] for m in item["Mounts"]}
        name = item["Name"]
        if labels.get("qwen38.deepspec.run") == str(SERVICE):
            require(name.startswith("/qwen38-deepspec-pypto-44453-"), "旧服务端口不符")
            servers.append(item["Id"])
        elif str(SERVICE) in mounts and any(Path(arg).name == "blueprint-agentx.py" for arg in item["Args"]):
            clients.append(item["Id"])
        elif any(str(RESULTS) in str(x) for x in [*mounts, *item["Args"], *labels.values()]):
            other.append(name)
        # A device mapping alone does not imply an active NPU process.
        # The separate eight-card npu-smi check still applies to every container.
        elif name not in RESIDENT_CONTAINERS and any(
                re.fullmatch(r"/dev/davinci[0-7]", x.get("PathOnHost", ""))
                for x in item["HostConfig"].get("Devices") or []):
            other.append(name)
    require(len(clients) <= 1 and len(servers) <= 1, "旧任务容器匹配不唯一")
    return clients, servers, other


def stop(cid):
    try:
        command("docker", "stop", "--time", "30", cid)
    except subprocess.CalledProcessError:
        if cid in command("docker", "ps", "-q", "--no-trunc").split():
            raise


def stop_old():
    clients, servers, _ = containers()
    if not clients and not servers:
        print("旧任务容器已退出", flush=True)
        return
    args = read(CELL / "command.json")
    require((OLD / "revision.txt").read_text().strip() == ORTHRUS and
            "--unsafe-override" in args and args[args.index("--url") + 1] == "http://127.0.0.1:44453",
            "旧任务身份不符")
    snapshot = OLD / ("stop-" + time.strftime("%Y%m%d-%H%M%S"))
    snapshot.mkdir()
    for name in ("request-progress.json", "tree-progress.json", "metrics-before.txt", "command.json"):
        shutil.copyfile(CELL / name, snapshot / name)
    if servers:
        try:
            with build_opener(ProxyHandler({})).open("http://127.0.0.1:44453/metrics", timeout=5) as resp:
                write(snapshot / "metrics-stop.json", json.load(resp))
        except OSError as exc:
            print("服务快照未取得", str(exc)[:80])
    q = read(snapshot / "request-progress.json")
    t = read(snapshot / "tree-progress.json")
    start = read(snapshot / "metrics-before.txt")["_agentx_capture"]["boundary_ns"]
    print("旧快照", t["drained"], "/32 树", q["completed"], "/4198 请求",
          "%.2f tok/s" % (q["output_tokens"] * 1e9 / (q["updated_ns"] - start)), flush=True)
    for cid in clients:
        stop(cid)
    for _ in range(15):
        if not containers()[1]:
            break
        time.sleep(1)
    for cid in containers()[1]:
        stop(cid)


def locked():
    root = Path(os.getenv("NPU_LOCK_DIR", "/tmp/qwen38-tp4-deepspec-" + str(os.getuid())))
    files = list(root.glob("*.lock")) + [OLD / ".ultimate.lock", SERVICE / ".lock"]
    files.extend(RESULTS.glob("*/.*lock"))
    held = []
    for path in files:
        if not path.is_file() or path.is_symlink():
            continue
        with path.open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(str(path))
    return held


def idle():
    for _ in range(24):
        info = command("npu-smi", "info")
        empty = [i for i in range(8) if re.search(r"No running processes found in NPU %d\b" % i, info)]
        active = containers()
        locks = locked()
        port = command("ss", "-Hlt", "sport = :44453")
        if len(empty) == 8 and not any(active) and not locks and not port:
            break
        time.sleep(3)
    require(len(empty) == 8 and not any(active) and not locks and not port,
            "资源未释放，空闲卡 %s 容器 %s 锁 %s 端口 %s" % (empty, active, locks[:4], port))
    hbm = {}
    card = None
    for line in info.splitlines():
        match = re.match(r"\|\s*(\d+)\s+\S+\s*\|", line)
        if match:
            card = int(match.group(1))
        if card in range(8) and re.search(r"\w+:\w+:\w+\.\d", line):
            pair = re.search(r"(\d+)\s*/\s*(\d+)\s*\|\s*$", line)
            if pair:
                hbm[card] = int(pair[1])
            card = None
    require(len(hbm) == 8, "未完整读取八卡 HBM")
    print("八卡空闲 0–7 HBM MiB", [hbm[i] for i in range(8)], "评测容器/锁/44453 无")
    return hbm


def head_identity():
    image = (STATE / "pypto-image").read_text().strip()
    image_id = command("docker", "image", "inspect", "--format", "{{.Id}}", image)
    code = """
import json, torch, pathlib, hashlib
rows=[]
for path in sorted(pathlib.Path("/checkpoint").glob("*.pt")):
    before=path.stat()
    obj=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    cfg=obj["config"]
    source=obj["source"]
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(8<<20),b""):
            digest.update(chunk)
    after=path.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
        raise RuntimeError("checkpoint changed")
    rows.append(dict(name=path.name,sha256=digest.hexdigest(),bytes=after.st_size,
        rank=obj["tp_rank"],tp=obj["tp_world_size"],step=obj["step"],format=obj["format"],
        role=obj["artifact_role"],block=cfg.get("block_size"),frozen=obj.get("frozen_target"),
        config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True,default=str).encode()).hexdigest(),
        source_sha256=hashlib.sha256(json.dumps(source,sort_keys=True,default=str).encode()).hexdigest()))
    del obj
print(json.dumps(rows))
"""
    rows = json.loads(command("docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
        "--user", "%s:%s" % (os.getuid(), os.getgid()), "-e", "HOME=/tmp", "-e", "TORCH_DEVICE_BACKEND_AUTOLOAD=0",
        "-v", str(HEAD) + ":/checkpoint:ro", "--entrypoint", "/opt/orthrus-runtime/bin/python",
        image_id, "-B", "-c", code))
    rows.sort(key=lambda row: row["rank"])
    require([row["rank"] for row in rows] == list(range(4)), "需要 TP4 四个独立分片")
    for key in ("step", "tp", "format", "role", "block", "config_sha256", "source_sha256"):
        require(len({row[key] for row in rows}) == 1, "分片元信息不一致 " + key)
    require(rows[0]["block"] == 32, "当前转换器要求 K32 权重")
    require(rows[0]["tp"] == 4 and rows[0]["role"] == "deployment" and
            rows[0]["format"] == "goal-plus-orthrus-draft-deployment-v1" and
            all(row["frozen"] is True for row in rows), "权重格式不符合 TP4 部署合同")
    require(type(rows[0]["step"]) is int and rows[0]["step"] != 200, "仍为旧 step 200 或步数无效")
    old = read(OLD / "head-conversion.json") if (OLD / "head-conversion.json").is_file() else {}
    reference = old.get("input_rank_sha256", {})
    if old.get("training_step") == 200 and reference:
        require(not ({row["sha256"] for row in rows} & set(reference.values())), "仍有旧 step 200 分片")
    for row in rows:
        print("rank", row["rank"], row["name"], row["sha256"])
    print("step", rows[0]["step"], "TP4 block", rows[0]["block"], "旧步数", old.get("training_step", "无记录"))
    return dict(path=str(HEAD), shards=rows, image_id=image_id, previous_step=old.get("training_step"))


def main():
    require(command("hostname", "-s") == "node7", "只允许 node7")
    with (WORK / ".newtpf-20261226.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if RUN.is_dir() and BACKUP.is_dir() and (RUN / "manifest.json").is_file():
            print("Phase 0 已完成", RUN)
            return
        require(RESULTS.is_dir() and not RESULTS.is_symlink() and not BACKUP.exists() and not RUN.exists(),
                "目录状态不符合首次归档条件，请先核查")
        stop_old()
        hbm = idle()
        head = head_identity()
        campaign = dict(host="node7", orthrus=ORTHRUS, mtp3=MTP3, blueprint=BLUEPRINT,
                        physical_groups=["0123", "4567"], head=head, idle_hbm_mib=hbm,
                        historical_performance_reuse=False, archive=str(BACKUP))
        require(not BACKUP.exists() and not RUN.exists(), "归档目标已存在")
        RESULTS.rename(BACKUP)
        try:
            RUN.mkdir(parents=True)
            write(RUN / "manifest.json", campaign)
        except BaseException:
            if RUN.exists() and not any(RUN.iterdir()):
                RUN.rmdir()
            if RESULTS.exists() and not any(RESULTS.iterdir()):
                RESULTS.rmdir()
            if not RESULTS.exists():
                BACKUP.rename(RESULTS)
            raise
        print("归档", BACKUP)
        print("新目录", RUN)
        print("版本", ORTHRUS[:7], MTP3[:7], BLUEPRINT[:7], "Phase 0 PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("Phase 0 FAILED " + str(exc)[:350]) from None
