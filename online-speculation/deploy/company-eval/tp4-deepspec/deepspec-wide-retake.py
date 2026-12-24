"""Validate, seed and merge a same-card C16/C32 DeepSpec Orthrus retake."""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import socket

import core_profile
from prepare import DATASETS, digest, write_json
import ultimate_match as match

OLD = "1a5426883d7820c0ebd17d40c92b8218718e0e89"
NEW = "85db479bc441bef70819ff92b30fce68e99d3615"
COUNTS = (1, 4, 8, 16, 32)
WIDE = (16, 32)
CARDS = "0,1,2,3"
STAGE = Path("0123/deepspec/deepspec-full/c32-16-8-4-1")


def load(path):
    return json.loads(path.read_bytes())


def read_report(stage):
    with (stage / "summary.csv").open() as f:
        return {(r["dataset"], int(r["concurrency"])): r for r in csv.DictReader(f)}


def cell(stage, arm, dataset, count):
    return stage / arm / dataset / f"c{count}.json"


def validate_pair(stage, dataset, count, header, fixed, ref_hash, mtp_launch, orth_prefix):
    base = load(cell(stage, "mtp3", dataset, count))
    orth = load(cell(stage, "orthrus", dataset, count))
    match.check_results(base, orth, fixed, ref_hash)
    expected_inputs = [(r["id"], len(r["tokens"])) for r in fixed]
    for arm, item in (("mtp3", base), ("orthrus", orth)):
        provenance = item["provenance"]
        expected = dict(header, arm=arm, dataset=dataset, concurrency=count, smoke=False)
        inputs = [(r["id"], r["prompt_tokens"]) for r in item["requests"]]
        if any(provenance.get(k) != v for k,v in expected.items()) or inputs != expected_inputs:
            raise ValueError(f"{stage}: {dataset}/C{count} {arm} provenance differs")
        if arm == "mtp3" and provenance["launch"] != mtp_launch:
            raise ValueError("MTP3 launch identity differs")
        if arm == "orthrus" and not provenance["launch"].startswith(orth_prefix):
            raise ValueError("Orthrus revision, image or head differs")
    return base, orth


def load_reference(stage, profile, image, host):
    raw = (stage / "fixture.json").read_bytes()
    fixture = json.loads(raw)
    header = dict(fixture_sha256=digest(raw), model_files=fixture["model_files"],
                  host=host, cards=CARDS, context=4096, max_tokens=2048, temperature=0,
                  top_p=1, core_profile=profile)
    config = (stage / "core-profile.json").read_bytes()
    if json.loads(config) != profile:
        raise ValueError("Historical profile differs from the exact 4K profile")
    launch = f"{match.PR28}/{image}/native-mtp3/tp4/core-{digest(config)}"
    fixed = {name: match.validate_reference(match.ref_path(stage, name), name, fixture["rows"][name],
                                           header, launch) for name in DATASETS}
    return header, launch, fixed


def copy_frozen(src, dst):
    if dst.exists():
        if dst.read_bytes() != src.read_bytes():
            raise ValueError(f"Frozen file differs: {dst}")
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def prepare(old_root, dest, conversion, image):
    stage = old_root / STAGE
    if not (old_root / "0123/deepspec/.ultimate-complete").is_file():
        raise ValueError("The historical node8 DeepSpec quartet has not completed")
    if (stage / "head-conversion.json").read_bytes() != conversion.read_bytes():
        raise ValueError("The current best_tpf_draft conversion differs from the historical head")
    profile = core_profile.profile("deepspec", WIDE)
    if (profile["context"], profile["slots"], profile["kv"], profile["step"],
            profile.get("matched_native_both")) != (4096, 32, 131072, 2048, True):
        raise ValueError("Expected the original 4K paired serving contract")
    header, launch, fixed = load_reference(stage, profile, image, socket.gethostname())
    previous = load(cell(stage, "orthrus", "gsm8k", 16))["provenance"]["launch"].split("/")
    if len(previous) < 5 or previous[:2] != [OLD, image] or not re.fullmatch("[0-9a-f]{64}", previous[2]):
        raise ValueError("Missing the historical Orthrus head identity")
    head = previous[2]
    prefix = f"{OLD}/{image}/{head}/orthrus/tp4/"
    old_rows, old_plan = read_report(stage), load(stage / "kv-effective.json")
    plan = {}
    for name in DATASETS:
        for count in COUNTS:
            key = f"{name}/c{count}"
            entry = old_plan[key]
            if name == "aime25" and count == 32:
                if entry.get("reason") != "insufficient prompts":
                    raise ValueError("Expected the original AIME25 C32 sample skip")
            else:
                if entry["status"] != "READY" or old_rows[name, count]["resource_status"] != "PASS":
                    raise ValueError(f"Missing valid historical pair for {key}")
                validate_pair(stage, name, count, header, *fixed[name], launch, prefix)
            if count in WIDE:
                plan[key] = entry
    receipt = dict(source=str(stage), image=image, host=header["host"], head=head)
    receipt_path = dest / "baseline-receipt.json"
    if receipt_path.exists() and load(receipt_path) != receipt:
        raise ValueError("Saved retake baseline differs")
    copy_frozen(stage / "fixture.json", dest / "fixture.json")
    copy_frozen(conversion, dest / "head-conversion.json")
    for name in DATASETS:
        copy_frozen(match.ref_path(stage, name), match.ref_path(dest, name))
        for count in WIDE:
            if plan[f"{name}/c{count}"]["status"] == "READY":
                copy_frozen(cell(stage, "mtp3", name, count), cell(dest, "mtp3", name, count))
    if not (dest / "kv-effective.json").exists():
        write_json(dest / "kv-effective.json", plan)
    (dest / "expected-head.sha256").write_text(head + "\n")
    write_json(receipt_path, receipt)
    print("Reused 17 audited PR28 cells and 9 frozen length vectors. AIME25 C32 stays skipped.")


def merge(dest):
    receipt = load(dest / "baseline-receipt.json")
    stage = Path(receipt["source"])
    old_rows, new_rows = read_report(stage), read_report(dest)
    image, head = receipt["image"], receipt["head"]
    profile = core_profile.profile("deepspec", WIDE)
    header, launch, fixed = load_reference(dest, profile, image, receipt["host"])
    plan = load(dest / "kv-effective.json")
    rows = []
    for name in DATASETS:
        for count in COUNTS:
            if name == "aime25" and count == 32:
                rows.append(dict(dataset=name, concurrency=count, status="SKIPPED_INSUFFICIENT_PROMPTS"))
                continue
            wide = count in WIDE
            version = NEW if wide else OLD
            source = dest if wide else stage
            report = (new_rows if wide else old_rows)[name, count]
            if wide and (plan[f"{name}/c{count}"]["status"] != "READY" or
                    cell(dest, "mtp3", name, count).read_bytes() != cell(stage, "mtp3", name, count).read_bytes()):
                raise ValueError(f"{name}/C{count}: capacity or baseline changed")
            base, orth = validate_pair(source, name, count, header, *fixed[name], launch,
                                       f"{version}/{image}/{head}/orthrus/tp4/")
            if int(report["output_length_differences"]) != 0:
                raise ValueError(f"{name}/C{count}: output_len_diff must be zero")
            m, o = base["summary"], orth["summary"]
            status = report["resource_status"]
            old_speed = float(old_rows[name, count]["orthrus_tok_s"])
            rows.append(dict(dataset=name, concurrency=count, status=status, orth_revision=version,
                physical_cards=CARDS, kv_tokens=profile["kv"], mtp3_tok_s=m["tok_s"],
                orth_tok_s=o["tok_s"], vs_mtp3_pct=100*(o["tok_s"]/m["tok_s"]-1) if status=="PASS" else None,
                old_orth_tok_s=old_speed, vs_1a54268_pct=100*(o["tok_s"]/old_speed-1) if status=="PASS" else None,
                output_len_diff=0, mtp3_accepted_per_round=m["draft_accepted_per_round"],
                orth_accepted_per_round=o["draft_accepted_per_round"], mtp3_ttft_p50_ms=m["ttft_ms_p50"],
                orth_ttft_p50_ms=o["ttft_ms_p50"], mtp3_tpot_mean_ms=m["tpot_ms_mean"],
                orth_tpot_mean_ms=o["tpot_ms_mean"], l16_k8_waves=o["l16_k8_waves"] if wide else None,
                l32_k4_waves=o["l32_k4_waves"] if wide else None,
                orth_sampled_process_peak_hbm_gib=orth["resources"]["sampled_process_peak_hbm_gib"] if wide else None,
                resource_notes=report.get("resource_notes", "")))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    target = dest / "deepspec-combined.tsv"
    with target.open("w") as out:
        writer = csv.DictWriter(out, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.4f}" if isinstance(v, float) else v for k,v in r.items()} for r in rows)
    lines = ["# DeepSpec 4K 等长吞吐变化（相对原生 PR28 MTP3）", "",
             "C1/C4/C8 使用 1a54268，C16/C32 使用 85db479。", "",
             "| 数据集 | C1 | C4 | C8 | C16 | C32 | L16/K8 波次（C16/C32） | L32/K4 波次（C32） | 采样 HBM 峰值 GiB |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in DATASETS:
        cells = [r for r in rows if r["dataset"] == name]
        gains = [f'{r["vs_mtp3_pct"]:+.2f}%' if r.get("vs_mtp3_pct") is not None else "—" for r in cells]
        wide = [r for r in cells if r["concurrency"] in WIDE and "l16_k8_waves" in r]
        first = "/".join(str(r["l16_k8_waves"]) for r in wide)
        second = next((r["l32_k4_waves"] for r in wide if r["concurrency"]==32), "—")
        peak = max(r["orth_sampled_process_peak_hbm_gib"] for r in wide)
        lines.append("| " + " | ".join([name,*gains,first,str(second),f"{peak:.2f}"]) + " |")
    lines += ["", "显存为新版 Orthrus 进程截至对应测点的四卡采样峰值最大值。— 表示样本不足或资源复核未通过。"]
    (dest / "deepspec-combined.md").write_text("\n".join(lines)+"\n")
    print(f"Wrote {target} and deepspec-combined.md (44 paired cells, 1 sample skip)")


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    sub = arg.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for key in ("old_root", "dest", "conversion"):
        prep.add_argument(key, type=Path)
    prep.add_argument("image")
    sub.add_parser("merge").add_argument("dest", type=Path)
    a = arg.parse_args()
    if a.command == "prepare":
        prepare(a.old_root.resolve(), a.dest, a.conversion, a.image)
    else:
        merge(a.dest)
