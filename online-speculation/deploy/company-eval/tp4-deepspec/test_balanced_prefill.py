import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

from prepare import write_json

spec=importlib.util.spec_from_file_location("balanced",Path(__file__).with_name("balanced-prefill-summary.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
c=m.common


class BalancedPrefillTests(unittest.TestCase):
    def test_four_way_global_selection_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            old,v2,new=(Path(tmp)/name for name in ("old","v2","new"))
            for p in (old,v2,new):p.mkdir()
            keys=set(c.KEYS)
            for s,mode,d in {(s,mode,d) for s,mode,d,k in c.KEYS}:
                keys.add((s,mode.replace("c8-4","c1"),d,"1"))
            for d in ("gsm8k","math500","aime25","humaneval","mbpp","livecodebench","mt-bench","alpaca","arena-hard-v2"):
                for conc in (1,4,8,16,32):
                    keys.add(("deepspec",f"w16-c{conc}" if conc>=16 else "w16-low",d,str(conc)))
            metric={m.OLD:(110,120,15),m.V2:(130,80,25),m.BALANCED:(115,90,18)}
            def row(k,rev):
                s,mode,d,conc=k
                skip=k==c.SKIP or (d=="aime25" and conc=="32")
                rate,ttft,tpot=metric[rev]
                return dict(mode=mode,dataset=d,C=conc,status="SKIPPED_KV insufficient" if skip else "PASS",
                   **{"native_mtp3_tok/s":"100","orth_tok/s":str(rate),"orth_vs_native_pct":str(rate-100),
                    "vllm_mtp3_tok/s":"120" if s=="deepspec" else "—","orth_vs_vllm_pct":"0",
                    "vllm_source":"historical","orth_TTFT_ms":str(ttft),"orth_TPOT_ms":str(tpot),
                    "native_TPOT_ms":"20"})
            for p,rev,selected in ((old,m.OLD,keys),(v2,m.V2,c.KEYS),(new,m.BALANCED,m.KEYS)):
                for suite in c.SUITES:
                    rows=[row(k,rev) for k in sorted(selected) if k[0]==suite]
                    if rows:c.write_tsv(p/f"{suite}-summary.tsv",rows)
                for group in {k[:2] for k in selected if k in c.KEYS}:
                    stage=c.stage(p,group);stage.mkdir(parents=True,exist_ok=True)
                    (stage/(".wave7-complete" if p==old else ".prefill-retake-complete")).write_text(rev)
                    for f in ("fixture.json","core-profile.json","head-conversion.json","cpuset.txt"):
                        (stage/f).write_text("same")
                    chosen=[k for k in selected if k[:2]==group and k in c.KEYS]
                    write_json(stage/"kv-effective.json",{f"{k[2]}/c{k[3]}":dict(status="SKIPPED_KV" if k==c.SKIP else "READY") for k in chosen})
                    if p!=old:
                        with (stage/"summary.csv").open("w") as f:
                            w=csv.DictWriter(f,fieldnames=["dataset","concurrency","resource_status"]);w.writeheader()
                            for k in chosen:
                                if k!=c.SKIP:w.writerow(dict(dataset=k[2],concurrency=k[3],resource_status="PASS"))
                    for k in chosen:
                        if k==c.SKIP:continue
                        for arm,source,values in (("mtp3",c.MTP,(100,100,20)),("orthrus",rev,metric[rev])):
                            write_json(c.cell_path(p,k,arm),dict(provenance=dict(launch=source+"/identity",
                                cards="0,1,2,3",output_policy="natural"),
                                summary=dict(zip(("tok_s","ttft_ms_mean","tpot_ms_mean"),values))))
            m.report(old,v2,new)
            self.assertEqual(c.load(new/"selection.json")["selected"],m.BALANCED)
            with (new/"combined-summary.tsv").open() as f:rows=list(csv.DictReader(f,delimiter="\t"))
            self.assertEqual(len(rows),66)
            for rev,count in ((m.BALANCED,7),(m.V2,6),(m.OLD,51)):
                self.assertEqual(sum(r["orth_source_rev"]==rev for r in rows),count)
            self.assertTrue((new/"combined-performance.svg").exists())
            c.cell_path(new,next(iter(m.VALID)),"mtp3").write_text("{}")
            with self.assertRaisesRegex(ValueError,"MTP3 bytes changed"):
                m.report(old,v2,new)


if __name__=="__main__":unittest.main()
