import csv
import importlib.util
from pathlib import Path
import tempfile
import os
from unittest.mock import patch
import unittest

import bench
import core_profile
from prepare import digest, write_json
import retake_baseline

spec = importlib.util.spec_from_file_location("prefill_report", Path(__file__).with_name("prefill-retake-summary.py"))
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class PrefillRetakeTests(unittest.TestCase):
    def test_strict_reuse_refuses_missing_baseline_and_changed_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            old,new = Path(tmp)/"old",Path(tmp)/"new"
            counts=(8,4)
            fixture=dict(context=262144,max_tokens=2048,model_files={"model":"same"},
                         rows={"bucket":[{"id":str(i),"tokens":[i]} for i in range(8)]})
            p=core_profile.profile("speed",counts,fixture)
            plan=core_profile.capacity_plan(fixture,p,counts)
            for folder in (old,new):
                write_json(folder/"fixture.json",fixture)
                write_json(folder/"core-profile.json",p)
                write_json(folder/"head-conversion.json",{"training_step":750})
                (folder/"cpuset.txt").write_text("0-95\n")
            write_json(old/"kv-effective.json",plan)
            launch=report.MTP+"/image/native-mtp3/tp4"
            data=(old/"fixture.json").read_bytes()
            prov=bench.result_header(data,fixture,False,"0,1,2,3",False)
            def record(c):
                result=dict(provenance=dict(prov,arm="mtp3",dataset="bucket",concurrency=c,
                            core_profile=p,launch=launch+"/core-"+digest((old/"core-profile.json").read_bytes()),
                            length_reference_sha256=None),
                            requests=[dict(id=r["id"],prompt_tokens=1) for r in fixture["rows"]["bucket"]],
                            summary=dict(requests=8,output_tokens=200,wall_s=2),resources={"ok":True})
                write_json(old/"mtp3"/"bucket"/f"c{c}.json",result)
            record(8)
            with self.assertRaisesRegex(ValueError,"missing 1 historical"):
                retake_baseline.reuse(old,new,"0,1,2,3",counts,launch,"head",True)
            self.assertFalse((new/"mtp3").exists())
            record(4)
            self.assertEqual(retake_baseline.reuse(old,new,"0,1,2,3",counts,launch,"head",True),"reuse")
            self.assertEqual((old/"mtp3/bucket/c4.json").read_bytes(),(new/"mtp3/bucket/c4.json").read_bytes())
            write_json(new/"core-profile.json",dict(p,cap=15))
            with self.assertRaisesRegex(ValueError,"identical effective profile"):
                retake_baseline.reuse(old,new,"0,1,2,3",counts,launch,"head",True)
            subset=Path(tmp)/"subset"
            subset.mkdir()
            for f in ("fixture.json","core-profile.json","head-conversion.json","cpuset.txt"):
                (subset/f).write_bytes((old/f).read_bytes())
            with patch.dict(os.environ,CORE_CELLS="bucket/c4"):
                self.assertEqual(retake_baseline.reuse(old,subset,"0,1,2,3",counts,launch,"head",True),"reuse")
            self.assertTrue((subset/"mtp3/bucket/c4.json").exists())
            self.assertFalse((subset/"mtp3/bucket/c8.json").exists())
            new_head = Path(tmp)/"new-head"
            new_head.mkdir()
            for f in ("fixture.json", "core-profile.json", "cpuset.txt"):
                (new_head/f).write_bytes((old/f).read_bytes())
            write_json(new_head/"head-conversion.json", {"training_step": 1000})
            write_json(old/"orthrus/bucket/c4.json", {"provenance": {"launch": "rev/image/old-head/orthrus/tp4"}})
            with self.assertRaisesRegex(ValueError, "checkpoint conversion differs"):
                retake_baseline.reuse(old, new_head, "0,1,2,3", counts, launch, "new-head", True)
            with self.assertRaisesRegex(ValueError, "complete native MTP3 baseline"):
                retake_baseline.reuse(old, new_head, "0,1,2,3", counts, launch, "new-head", False, True)
            with patch.dict(os.environ, CORE_CELLS="bucket/c4"):
                self.assertEqual(retake_baseline.reuse(old, new_head, "0,1,2,3", counts, launch, "new-head", True, True), "reuse")
            receipt = retake_baseline.load(new_head/"retake-mtp-reuse.json")
            self.assertEqual(receipt["new_orthrus_head_sha256"], "new-head")
            self.assertNotEqual(receipt["source_conversion_sha256"], receipt["new_conversion_sha256"])
            self.assertEqual((old/"mtp3/bucket/c4.json").read_bytes(), (new_head/"mtp3/bucket/c4.json").read_bytes())
            self.assertFalse((new_head/"mtp3/bucket/c8.json").exists())

    def test_merge_13_and_retain_51(self):
        with tempfile.TemporaryDirectory() as tmp:
            old,new = Path(tmp)/"old",Path(tmp)/"new"
            old.mkdir();new.mkdir()
            keys=set(report.KEYS)
            for suite,mode,d in {(s,m,d) for s,m,d,c in report.KEYS}:
                keys.add((suite,mode.replace("c8-4","c1"),d,"1"))
            for d in ("gsm8k","math500","aime25","humaneval","mbpp","livecodebench","mt-bench","alpaca","arena-hard-v2"):
                for c in (1,4,8,16,32):
                    keys.add(("deepspec",f"w16-c{c}" if c>=16 else "w16-low",d,str(c)))
            def row(k, rate):
                s,m,d,c=k
                skip=k==report.SKIP or (d=="aime25" and c=="32")
                return dict(mode=m,dataset=d,C=c,status="SKIPPED_KV insufficient" if skip else "PASS",
                    **{"native_mtp3_tok/s":"100","orth_tok/s":str(rate),"orth_vs_native_pct":str(rate-100),
                    "vllm_mtp3_tok/s":"120" if s=="deepspec" else "—","orth_vs_vllm_pct":"0",
                    "vllm_source":"historical","orth_TTFT_ms":"50","orth_TPOT_ms":"8","native_TPOT_ms":"10",
                    "orth_accept":"5"})
            for suite in report.SUITES:
                report.write_tsv(old/f"{suite}-summary.tsv",[row(k,110) for k in sorted(keys) if k[0]==suite])
                if suite!="deepspec":
                    report.write_tsv(new/f"{suite}-summary.tsv",[row(k,130) for k in sorted(report.KEYS) if k[0]==suite])
            for k in report.KEYS:
                for folder, rev, marker in ((old,report.OLD,".wave7-complete"),(new,report.NEW,".prefill-retake-complete")):
                    stage=report.stage(folder,k);stage.mkdir(parents=True,exist_ok=True)
                    (stage/marker).write_text(rev)
                    for f in ("fixture.json","core-profile.json","head-conversion.json","cpuset.txt","kv-effective.json"):
                        (stage/f).write_text("same")
                    if k==report.SKIP:continue
                    for arm, source in (("mtp3",report.MTP),("orthrus",rev)):
                        write_json(report.cell_path(folder,k,arm),{"provenance":{"launch":source+"/image/head","cards":"0,1,2,3","output_policy":"natural"}})
            report.merge(old,new)
            with (new/"combined-summary.tsv").open() as stream:
                result=list(csv.DictReader(stream,delimiter="\t"))
            self.assertEqual(len(result),66)
            self.assertEqual(sum(r["orth_source_rev"]==report.NEW for r in result),13)
            self.assertEqual(sum(r["orth_source_rev"]==report.OLD for r in result),51)
            self.assertTrue((new/"combined-performance.svg").exists())
            self.assertTrue((new/"combined-decode.svg").exists())
            key=next(iter(report.VALID))
            report.cell_path(new,key,"mtp3").write_text("{}")
            with self.assertRaisesRegex(ValueError,"MTP3 baseline differs"):
                report.merge(old,new)


if __name__ == "__main__":
    unittest.main()
