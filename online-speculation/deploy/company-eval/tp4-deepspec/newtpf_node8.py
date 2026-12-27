"""Transfer a self-contained article evaluation from node7 to a private node8 directory."""
import errno
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

import newtpf_articles as articles
import newtpf_node7 as node

WORK = node.WORK
REMOTE = "root@7.150.0.37"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", REMOTE]
require, read, sha = node.require, node.read, node.plan.sha256
BASENAME = "article50-node8-"
MODEL = WORK.parent / "Qwen3.8-27B"
FILES = ("eval_runtime.py", "newtpf_node8.py", "newtpf_articles.py", "newtpf_node7.py", "newtpf_phase0.py",
         "newtpf_phase1.py", "newtpf_plan.py", "native_mtp.py", "cpu_layout.py",
         "newtpf_blueprint.json", "ultimate-compat.py", "agentx-scheduler-metrics.py")


def host(name):
    require(node.initial.command("hostname", "-s") == name, "Expected " + name)


def remote(*args):
    return subprocess.check_output([*SSH, shlex.join(map(str, args))], text=True).strip()


def sync(src, dest):
    subprocess.run(["rsync", "-aL", "--partial", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=12",
                    str(src), REMOTE + ":" + str(dest)], check=True)


def image_id(image):
    return node.initial.command("docker", "image", "inspect", "--format", "{{.Id}}", image)


def ensure_image(image):
    require(image_id(image) == image, "node7 image mismatch")
    try:
        current = remote("docker", "image", "inspect", "--format", "{{.Id}}", image)
    except subprocess.CalledProcessError:
        print("Copying missing runtime image", flush=True)
        with subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE) as export:
            load = subprocess.run([*SSH, "docker load"], stdin=export.stdout, stdout=subprocess.DEVNULL)
            require(export.wait() == 0 and load.returncode == 0, "Docker image transfer failed")
        current = remote("docker", "image", "inspect", "--format", "{{.Id}}", image)
    require(current == image, "node8 runtime image mismatch")


def tree_hashes(root):
    return {str(f.relative_to(root)): sha(f) for f in sorted(root.rglob("*")) if f.is_file()}


def check_head(meta, raw=None):
    require(meta["training_step"] == 500 and meta["input_tp"] == 4, "Expected Step 500 TP4")
    inputs = meta["input_rank_sha256"]
    require(set(inputs) == {"deployment_rank%d.pt" % i for i in range(4)}
            and all(re.fullmatch("[a-f0-9]{64}", digest) for digest in inputs.values()), "TP4 shards missing")
    if raw is not None:
        require(inputs == {row["name"]: row["sha256"] for row in raw["shards"]},
                "Step 500 shard mismatch")
    require(set(meta["rank_sha256"]) == {"rank0.safetensors", "rank1.safetensors"}, "TP2 head missing")


def stage_payload(root):
    identity = read(node.ROOT/"service-identity.json")
    receipt = read(node.ROOT/"manifest.json")
    require(identity["source"] == receipt["orthrus"] == node.initial.ORTHRUS and
            receipt["mtp3"] == node.initial.MTP3 and receipt["blueprint"] == node.initial.BLUEPRINT,
            "Phase 0 source mismatch")
    require(identity["image"] == receipt["head"]["image_id"], "Image mismatch")
    head = Path(identity["head"])
    meta = read(head / "conversion.json")
    check_head(meta, receipt["head"])
    require(meta == read(node.ROOT/"head-conversion.json"), "Head receipt mismatch")
    require(tree_hashes(node.CANDIDATE) == identity["files"], "Orthrus copy differs from sealed package")
    node.verify_blueprint(node.BLUEPRINT, read(node.HERE/"newtpf_blueprint.json"))
    inputs = articles.freeze_inputs(root, include_mtp=False)
    ignored = shutil.ignore_patterns("*.pyc", "__pycache__", ".git", "build_output")
    shutil.copytree(inputs["client"], root/"client", ignore=ignored, symlinks=False)
    shutil.copytree(node.CANDIDATE, root/"orth-serving", ignore=ignored)
    for name in read(node.HERE/"newtpf_blueprint.json"):
        path = root/"blueprint"/name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(node.BLUEPRINT/name, path)
    mtp = articles.mtp3_source()
    (root/"mtp3").mkdir()
    with subprocess.Popen(["git", "-C", str(mtp.parent), "archive", node.initial.MTP3 + ":" + mtp.name],
                          stdout=subprocess.PIPE) as source:
        subprocess.run(["tar", "-xf", "-", "-C", str(root/"mtp3")], stdin=source.stdout, check=True)
        require(source.wait() == 0, "MTP3 export failed")
    scripts = root/"eval"
    scripts.mkdir()
    for name in FILES:
        shutil.copyfile(node.HERE/name, scripts/name)
    for name in ("device_probe.py", "modelscope-shards.json", "depth-study/model_view.py"):
        (root/name).parent.mkdir(exist_ok=True)
        shutil.copyfile(node.HERE.parent/name, root/name)
    (root/"head").mkdir()
    for name in ("manifest.json", "conversion.json"):
        shutil.copyfile(head/name, root/"head"/name)
    digests = tree_hashes(root)
    for name, digest in meta["rank_sha256"].items():
        require(sha(head/name) == digest, "Head checksum mismatch: " + name)
        digests["head/"+name] = digest
    node.freeze(root/"bundle.json", dict(image=identity["image"], mtp3=node.initial.MTP3,
                orthrus=node.initial.ORTHRUS, blueprint=node.initial.BLUEPRINT, files=digests))
    return head, identity["image"]


def verify(root):
    data = read(root/"bundle.json")
    require((data["mtp3"], data["orthrus"], data["blueprint"]) ==
            (node.initial.MTP3, node.initial.ORTHRUS, node.initial.BLUEPRINT), "Revision mismatch")
    for name, digest in data["files"].items():
        require(sha(root/name) == digest, "Transfer mismatch: " + name)
    require("head/conversion.json" in data["files"], "Missing sealed head receipt")
    check_head(read(root/"head/conversion.json"))
    require(len(read(root/"inputs.json")) == 50, "Article count mismatch")
    require(image_id(data["image"]) == data["image"], "Image unavailable")
    return data["image"]


def model_files(root):
    manifest = read(root/"modelscope-shards.json")
    return manifest["shards"]


def missing_model(root):
    shards = model_files(root)
    return [name for name, spec in shards.items()
            if not (MODEL/name).is_file() or (MODEL/name).stat().st_size != spec["size"]
            or sha(MODEL/name) != spec["sha256"]]


def prepare_model(root):
    # A private model view can combine verified existing shards and transferred replacements.
    subdir = root/"model"
    subdir.mkdir(exist_ok=True)
    for name, spec in model_files(root).items():
        dest = subdir/name
        if dest.is_symlink() or not dest.exists():
            source = (MODEL/name).resolve(strict=True)
            require(not dest.is_symlink() or dest.resolve() == source, "Unexpected shard link " + name)
            with tempfile.TemporaryDirectory(dir=subdir) as tmp:
                staged = Path(tmp)/name
                try:
                    os.link(source, staged)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    shutil.copyfile(source, staged)
                require(sha(staged) == spec["sha256"], "Base shard mismatch: " + name)
                staged.replace(dest)
        require(dest.stat().st_size == spec["size"] and sha(dest) == spec["sha256"], "Base shard mismatch: " + name)
    from runpy import run_path
    metadata_hashes = run_path(str(root/"depth-study/model_view.py"))["METADATA"]
    for name, digest in metadata_hashes.items():
        path = subdir/name
        require(path.is_file() and sha(path) == digest, "Model metadata mismatch " + name)
    revision = read(root/"modelscope-shards.json")["huggingface_revision"]
    metadata = subdir/".cache/huggingface/download/config.json.metadata"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(revision + "\n")
    node.freeze(root/"model-verified.json", dict(revision=revision, shards=model_files(root)))
    return subdir


def check_container_model(root, image):
    code = """from pathlib import Path
import sys
from safetensors import safe_open
for name in sys.argv[1:]:
    with safe_open(Path('/models/qwen') / name, framework='pt', device='cpu') as f:
        assert f.keys(), name
print('Container opened', len(sys.argv)-1, 'model shards')"""
    subprocess.run(["docker", "run", "--rm", "--pull=never", "--network=none",
                    "-e", "TORCH_DEVICE_BACKEND_AUTOLOAD=0",
                    "-v", str(root/"model")+":/models/qwen:ro", "--entrypoint",
                    "/opt/orthrus-runtime/bin/python", image, "-B", "-c", code,
                    *model_files(root)], check=True)


def transfer():
    host("node7")
    require(remote("hostname", "-s") == "node8", "Wrong destination")
    dest = Path(remote("mktemp", "-d", WORK/(BASENAME+"XXXXXX")))
    require(dest.parent == WORK and re.fullmatch(BASENAME+r"[a-zA-Z0-9]{6}", dest.name), "Invalid destination")
    print("node8 directory", dest, flush=True)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        root = Path(tmp)
        head, image = stage_payload(root)
        ensure_image(image)
        sync(str(root)+"/", str(dest)+"/")
        require(remote("sha256sum", dest/"bundle.json").split()[0] == sha(root/"bundle.json"),
                "Bundle manifest mismatch")
        for name in read(head/"conversion.json")["rank_sha256"]:
            sync(head/name, dest/"head"/name)
        remote("mkdir", "-p", dest/"model")
        for path in sorted(MODEL.iterdir()):
            if path.is_file() and not path.name.startswith(".") and path.suffix in (".json", ".txt", ".model", ".tiktoken", ".jinja"):
                sync(path, dest/"model"/path.name)
        script = dest/"eval/newtpf_node8.py"
        missing = json.loads(remote("python3", "-B", script, "missing", dest))
        require(set(missing) <= set(model_files(root)), "Unexpected missing files")
        print("Base model shards to copy", len(missing), flush=True)
        for name in missing:
            sync(MODEL/name, dest/"model"/name)
        print(remote("python3", "-B", script, "verify", dest), flush=True)
    remote("python3", "-B", "-c", "from pathlib import Path; import sys; Path(sys.argv[1]).write_text(sys.argv[2]+'\\n')",
           WORK/"latest-article50-node8.txt", dest)
    print("NODE8_ARTICLE_SYNC_PASS", dest, flush=True)


def prepare_node8(bundle, root):
    host("node8")
    require((bundle/"verified.json").is_file(), "Run transfer verification first")
    image = verify(bundle)
    require(read(bundle/"verified.json") == {"image": image, "bundle": sha(bundle/"bundle.json")},
            "Transfer receipt mismatch")
    node.MODEL = bundle/"model"
    node.BLUEPRINT = bundle/"blueprint"
    node.CANDIDATE = bundle/"orth-serving"
    node.freeze(root/"inputs.json", read(bundle/"inputs.json"))
    return dict(client=bundle/"client", input=bundle/"input", mtp3=bundle/"mtp3"), bundle/"head", image


def main():
    mode = sys.argv[1]
    if mode == "transfer":
        transfer()
        return
    host("node8")
    root = Path(sys.argv[2]).resolve()
    require(root == node.HERE.parent and root.parent == WORK and root.name.startswith(BASENAME), "Unexpected bundle")
    if mode == "missing":
        print(json.dumps(missing_model(root)))
    elif mode == "verify":
        image = verify(root)
        prepare_model(root)
        check_container_model(root, image)
        # Run the same dependency imports offline before allocating any device.
        subprocess.run(["docker", "run", "--rm", "--pull=never", "--network=none",
                        "-v", str(root/"client")+":/client:ro", "-v", str(root/"blueprint")+":/blueprint:ro",
                        "-v", str(root/"eval")+":/eval:ro", "--entrypoint", "/bin/bash", image, "-ec",
                        'source /opt/runtime-env.sh; export TORCH_DEVICE_BACKEND_AUTOLOAD=0; '
                        'PYTHONPATH="/client:/eval:$PYTHONPATH" /opt/orthrus-runtime/bin/python -B -c '
                        '"import httpx, article_summary.cli"; '
                        'PYTHONPATH="/blueprint:/eval:$PYTHONPATH" /opt/orthrus-runtime/bin/python -B -c '
                        '"import newtpf_phase1"'], check=True, stdout=subprocess.DEVNULL)
        node.freeze(root/"verified.json", dict(image=image, bundle=sha(root/"bundle.json")))
        print("Verified 50 articles, Step 500, both revisions, image and 18 base shards")
    elif mode == "run":
        directory = Path(tempfile.mkdtemp(prefix="run-", dir=root))
        (root/"latest-run.txt").write_text(str(directory)+"\n")
        print("Results", directory, flush=True)
        articles.run(directory, bundle=root)
    elif mode == "progress":
        pointer = root/"latest-run.txt"
        if pointer.exists():
            articles.progress(Path(pointer.read_text().strip()))
        else:
            print("No run started yet")
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
