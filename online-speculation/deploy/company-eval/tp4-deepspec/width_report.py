"""Join the two Orthrus runs to one fresh, same-card MTP3 measurement per cell."""

import argparse
import csv
import json
import re
from pathlib import Path

import core_profile as core
from prepare import digest


def cache_tokens(path):
    if not path.is_file():
        return None
    sizes = re.findall(r"(?:GPU|NPU) KV cache size:\s*([0-9,]+) tokens", path.read_text(errors="replace"))
    return int(sizes[-1].replace(",", "")) if sizes else None


def compare(cells, group, dataset, active, smoke, fixture_hash, inputs):
    row = dict(dataset=dataset, concurrency=active, requests=len(inputs))
    common = None
    for label, result in cells.items():
        info = result["provenance"].copy()
        launch = info.pop("launch").split("/core-")[0]
        arm = info.pop("arm")
        p = info.pop("core_profile")
        expected = core.profile("w8" if label == "mtp3" else label, group)
        if arm != ("mtp3" if label == "mtp3" else "orthrus") or expected != p:
            raise ValueError(f"{label}: wrong arm or width profile")
        if label != "mtp3":
            if result["health"]["config"]["kv_admission_budget_tokens"] != p["kv"]:
                raise ValueError("Unexpected effective KV budget")
            row[label + "_step"] = p["step"]
            row[label + "_dual"] = p["dual"]
            if label == "w16" and launch != row["w8_launch"]:
                raise ValueError("Orthrus code, image or head differs across widths")
        if common is not None and common != info:
            raise ValueError(f"{dataset} C{active}: incompatible provenance for {label}")
        common = info
        if (info["fixture_sha256"], info["dataset"], info["concurrency"], info["smoke"],
            info["output_policy"], info["max_tokens"]) != (fixture_hash, dataset, active, smoke,
                                                            "natural", 32 if smoke else p["output"]):
            raise ValueError(f"{dataset} C{active}: unexpected inputs or generation policy")
        if [(r["id"], r["prompt_tokens"]) for r in result["requests"]] != inputs:
            raise ValueError(f"{dataset} C{active}: request list changed")
        row.update(cards=info["cards"], pypto_kv_budget=p["kv"], slots=p["slots"], vllm_step=p["vllm_step"])
        row[label + "_launch"] = launch
        stats = result["summary"]
        for key in ("tok_s", "draft_accepted_per_round", "client_peak_in_flight", "output_tokens",
                    "wall_s", "cap_hits", "ttft_ms_p95", "tpot_ms_p95", "rounds", "proposed",
                    "accepted", "capacity_fallbacks", "dual_view_waves", "preemptions"):
            row[f"{label}_{key}"] = stats.get(key)
    for a, b in (("w8", "mtp3"), ("w16", "mtp3"), ("w16", "w8")):
        row[f"{a}_vs_{b}_pct"] = 100 * (row[a + "_tok_s"] / row[b + "_tok_s"] - 1)
        pairs = list(zip(cells[a]["requests"], cells[b]["requests"]))
        row[f"{a}_vs_{b}_length_diff"] = sum(x["completion_tokens"] != y["completion_tokens"] for x, y in pairs)
        key = "output_ids_sha256"
        row[f"{a}_vs_{b}_ids_diff"] = (sum(x[key] != y[key] for x, y in pairs)
                                        if all(x.get(key) and y.get(key) for x, y in pairs) else None)
    return row


def report(root):
    smoke = root.name == "smoke"
    data = (root / "c1/w8/fixture.json").read_bytes()
    fixture = json.loads(data)
    rows = []
    for group in ((1,), (4, 8), (16,), (32,)):
        base = root / ("c" + "-".join(map(str, group)))
        if any((base / width / "fixture.json").read_bytes() != data for width in core.WIDTHS):
            raise ValueError(f"{base}: fixture differs across launches")
        kv = cache_tokens(base / "w8/mtp3-server.log")
        budgets = {}
        for width in core.WIDTHS:
            config = json.loads((base / width / "pypto-config.json").read_bytes())
            core.check_config(config, core.profile(width, group))
            budgets[width + "_kv_bytes_per_rank"] = config["orthrus"].get("kv_bytes_per_rank")
        for name in core.datasets(fixture, core.profile("w8", group), smoke):
            for c in group:
                inputs = [(r["id"], len(r["tokens"])) for r in fixture["rows"][name]]
                cells = {}
                for label in ("mtp3", *core.WIDTHS):
                    path = base / ("w8/mtp3" if label == "mtp3" else f"{label}/orthrus") / name / f"c{c}.json"
                    cells[label] = json.loads(path.read_bytes())
                row = compare(cells, group, name, c, smoke, digest(data), inputs[:c] if smoke else inputs)
                row["vllm_kv_tokens_logged"] = kv
                row.update(budgets)
                rows.append(row)
    if len({(r["w8_launch"], r["mtp3_launch"]) for r in rows}) != 1:
        raise ValueError("Serving revision, image or head changed across groups")
    with (root / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# DeepSpec TP4 · " + ("短测" if smoke else "自然 EOS"),
             "", "吞吐为含 prefill 的输出 tok/s，接受数不含额外提交的 token。峰值为客户端在途数。",
             "C16 的 W8 使用 Dual-View，W16 使用分组执行。AIME25 共 30 题，C32 未满载。",
             "", "|数据集|并发|请求|峰值 MTP/W8/W16|MTP3|W8|相对 MTP3|W16|相对 MTP3|接受/轮 MTP/W8/W16|W8 与 W16 输出 ID 不同|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(("|{dataset}|{concurrency}|{requests}|{mtp3_client_peak_in_flight}/{w8_client_peak_in_flight}/"
                      "{w16_client_peak_in_flight}|{mtp3_tok_s:.2f}|{w8_tok_s:.2f}|{w8_vs_mtp3_pct:+.2f}%|"
                      "{w16_tok_s:.2f}|{w16_vs_mtp3_pct:+.2f}%|{mtp3_draft_accepted_per_round:.2f}/"
                      "{w8_draft_accepted_per_round:.2f}/{w16_draft_accepted_per_round:.2f}|{w16_vs_w8_ids_diff}|").format(**row))
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print(root / "summary.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
