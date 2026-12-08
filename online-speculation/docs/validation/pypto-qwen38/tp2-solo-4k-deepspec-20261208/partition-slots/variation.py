from pathlib import Path
p = Path("pypto-serving-qwen3.8-27B/serving/orthrus/kernels/paged_attention.py")
s = p.read_text().replace("one_pass=False, partition_tokens=None, reuse_scores=False):",
                          "one_pass=False, partition_tokens=None, reuse_scores=False, split_slots=2):")
s = s.replace("name_hint=\"orthrus_split_history\", optimizations=[pl.cross_core_slot(slot_num=2)]",
              "name_hint=\"orthrus_split_history\", optimizations=[pl.cross_core_slot(slot_num=split_slots)]")
s = s.replace("partition_tokens=None, reuse_scores=False):",
              "partition_tokens=None, reuse_scores=False, split_slots=2):")
s = s.replace("partition_tokens=partition_tokens, reuse_scores=reuse_scores)",
              "partition_tokens=partition_tokens, reuse_scores=reuse_scores, split_slots=split_slots)")
p.write_text(s)
