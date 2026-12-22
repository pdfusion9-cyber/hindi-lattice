#!/usr/bin/env python3
"""Write deterministic Unicode and digit arithmetic primitive JSON tables."""
import argparse,json,unicodedata
from pathlib import Path
from primitive_arithmetic import write_numeric_primitive_payload,character_primitive
def main():
 p=argparse.ArgumentParser();p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--characters",default="0123456789+-*/=()[]{}.,%π∞√∑Δ±°१२३४५६७८९०");a=p.parse_args()
 a.output_dir.mkdir(parents=True,exist_ok=True)
 payload=write_numeric_primitive_payload(a.output_dir)
 rows=[character_primitive(ch) for ch in dict.fromkeys(a.characters)]
 (a.output_dir/"character_primitives.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({"digit_pairs":payload["pair_count"],"digits":len(payload["digits"]),"characters":len(rows),"model_weights_modified":False,"optimizer_steps":0},indent=2))
if __name__=="__main__":main()
