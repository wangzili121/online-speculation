"""Compare the qualified deployment with matched AR and MTP3 and report measured brackets."""

import argparse
import json
from pathlib import Path


def load(path):
    run = json.loads(path.read_text())
    if not run["complete"]:
        raise ValueError(f"Incomplete report {path}")
    if any(row["first_difference"] is not None for row in run["samples"]):
        raise ValueError(f"AR parity failed in {path}")
    return run


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("release", type=Path)
    parse.add_argument("native", type=Path)
    args = parse.parse_args()
    release = load(args.release)
    ar = load(args.native / "ar-phase-profile.json")
    mtp3 = load(args.native / "mtp3-phase-profile.json")
    if ar["identity"] != mtp3["identity"]:
        raise ValueError("AR and MTP3 were not run with the same configuration")
    for key in ("cards", "host", "config", "weights_index", "prompts", "budget", "per_request_prefill"):
        if release[key] != ar["identity"][key]:
            raise ValueError(f"Release workload differs in {key}")
    native = mtp3["samples"][0]["tok_s"]
    samples = [
        {"pattern": row["pattern"], "acceptance": row["accepted_per_round"],
         "tok_s": row["tok_s"], "gap_to_mtp3_percent": (row["tok_s"]/native-1)*100}
        for row in release["samples"]
    ]
    replay = sorted((r for r in samples if r["pattern"] != "real"), key=lambda r: r["acceptance"])
    win = next((p for p in replay if p["tok_s"] > native), None)
    bounds = []
    for a,b in zip(replay, replay[1:]):
        if a["tok_s"] < native < b["tok_s"] and a["acceptance"] < b["acceptance"]:
            interpolated = a["acceptance"] + ((native-a["tok_s"])/(b["tok_s"]-a["tok_s"])
                                     * (b["acceptance"]-a["acceptance"]))
            bounds.append(dict(estimated_acceptance=interpolated, endpoints=[a,b]))
    output = {
        "deployment": release["source"], "reference": ar["identity"]["source"], "cards": release["cards"],
        "AR_tok_s": ar["samples"][0]["tok_s"], "MTP3_tok_s": native,
        "samples": samples, "first_measured_win": win, "interpolated_brackets": bounds,
    }
    print(json.dumps(output,indent=2))


if __name__ == "__main__":
    main()
