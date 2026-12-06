"""Exercise the deployable paired target and rollback reducers without drafting."""

import os
from pathlib import Path
from unittest.mock import patch
import guard_phase_profile
from benchmark_helpers import sha256, write_json
from compare_native import make_prompts
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus.runner import OrthrusRunner
from state_probe_aligned import check_high_slot_rollback


def main():
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    prompts = make_prompts(engine.tokenizer)[:32]
    longest = max(prompts, key=len)
    prompts = [p if len(p) >= 264 else [*p, *longest[len(p):264]] for p in prompts]
    original = OrthrusRunner.compile_programs

    def only_target(runner):
        runner.draft_rows.clear()
        return original(runner)

    with patch.object(OrthrusRunner, "compile_programs", only_target):
        engine.start()
    try:
        data = check_high_slot_rollback(engine.runner, prompts)
    finally:
        engine.stop()
    write_json(Path("paired-target-state-only.json"), {
        "complete": True, "source": Path("release-sha").read_text().strip(),
        "config": sha256(config.model_root / "config.json"),
        "weights_index": sha256(config.model_root / "model.safetensors.index.json"),
        "identity": {"cards": os.environ["ASCEND_RT_VISIBLE_DEVICES"]},
        "cases": data,
    })
    print("Aligned full 32 states and next logits match", flush=True)


if __name__ == "__main__":
    guard_phase_profile.main = main
    guard_phase_profile.run()
