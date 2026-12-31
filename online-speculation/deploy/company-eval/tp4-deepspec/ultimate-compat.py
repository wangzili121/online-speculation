"""K32 checkpoint compatibility and lightweight metrics on an isolated serving copy.

Fail closed if the final revision changes an expected source anchor. Already
implemented upstream compatibility is retained. No inference policy is changed.
"""
from pathlib import Path
import sys


def update(path, pairs):
    original = text = path.read_text()
    for marker, old, new in pairs:
        if marker in text:
            continue
        if text.count(old) != 1:
            raise ValueError(f"Unexpected final source anchor in {path}: {old[:70]}")
        text = text.replace(old, new, 1)
    if text != original:
        path.write_text(text)


def adapt_k32(root):
    config = root/'serving/orthrus/config.py'
    update(config, [
        ('TRAINED_BLOCK_SIZES = (16, 32)', 'BLOCK_WIDTH = 16\n', 'BLOCK_WIDTH = 16\nTRAINED_BLOCK_SIZES = (16, 32)\n'),
        ('trained_block_size = manifest["block_size"]', '        block_size = manifest["block_size"]',
         '        trained_block_size = manifest["block_size"]'),
        ('trained_block_size not in TRAINED_BLOCK_SIZES',
         '    if type(block_size) is not int or block_size != BLOCK_WIDTH:\n        raise ValueError(f"TP4 Orthrus supports checkpoint block_size {BLOCK_WIDTH}, got {block_size}")',
         '    if type(trained_block_size) is not int or trained_block_size not in TRAINED_BLOCK_SIZES:\n        raise ValueError(f"Unsupported Orthrus checkpoint block_size {trained_block_size}")\n    block_size = BLOCK_WIDTH'),
    ])
    update(root/'serving/orthrus/checkpoint.py', [
        ('from .config import TRAINED_BLOCK_SIZES', 'from .config import BLOCK_WIDTH', 'from .config import TRAINED_BLOCK_SIZES'),
        ('not in TRAINED_BLOCK_SIZES','manifest.get("block_size") != BLOCK_WIDTH','manifest.get("block_size") not in TRAINED_BLOCK_SIZES'),
    ])


def apply(root):
    adapt_k32(root)
    update(root/'serving/orthrus/runtime.py', [
        ('self.accepted_histogram =', '        self.rounds = self.proposed = self.accepted = 0',
         '        self.rounds = self.proposed = self.accepted = 0\n        self.accepted_histogram = [0] * BLOCK_WIDTH'),
        ('accepted_histogram=list(self.accepted_histogram)', '                      rounds=self.rounds, proposed=self.proposed, accepted=self.accepted,',
         '                      rounds=self.rounds, proposed=self.proposed, accepted=self.accepted,\n                      accepted_histogram=list(self.accepted_histogram),'),
        ('entropy_wave_packing=self.entropy_wave_packing', '                      rounds=self.rounds, proposed=self.proposed, accepted=self.accepted,',
         '                      rounds=self.rounds, proposed=self.proposed, accepted=self.accepted,\n                      entropy_wave_packing=self.entropy_wave_packing,'),
        ('result["embedding_shard_bytes"]', '        if self.router is not None:\n            result["dynamic_width"] = self.router.stats()',
         '        result["sharded_embedding"] = getattr(get_config(), "sharded_embedding", False)\n        result["host_prefix_mirror_active"] = self.runner.prefix_mirrors is not None\n        result["effective_prefix_entries"] = self.runner.cache.max_prefix_entries\n        if result["sharded_embedding"]:\n            result["embedding_shard_bytes"] = [int(shard.nbytes) for shard in self.runner.weights[0].shards]\n        if self.router is not None:\n            result["dynamic_width"] = self.router.stats()'),
    ])
    update(root/'serving/orthrus/closed_loop/runtime.py', [
        ('runtime.accepted_histogram[count] += 1','        runtime.accepted += sum(accepted)\n        return answers',
         '        runtime.accepted += sum(accepted)\n        for count in accepted:\n            runtime.accepted_histogram[count] += 1\n        return answers'),
    ])
    update(root/'run.sh', [
        ('orth["orthrus"]["entropy_wave_packing"]', '        orth["orthrus"]["dynamic_block"] = True',
         '        orth["orthrus"]["dynamic_block"] = True\n        orth["orthrus"]["entropy_wave_packing"] = config.entropy_wave_packing'),
    ])


if __name__=='__main__':
    apply(Path(sys.argv[1]))
