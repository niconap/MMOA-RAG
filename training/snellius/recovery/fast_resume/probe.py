"""Validate storage and time different query batches on a CPU allocation."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from resume import install_ram_storage
from storage import install_db_ram, install_stage_timer
root=Path('training/snellius/hotpotqa_3b').resolve()
sys.path.insert(0,str(root))
import retrieval
config=json.loads((root/'config.json').read_text())
install_ram_storage(retrieval)
install_db_ram(retrieval,config)
install_stage_timer(retrieval)
start=time.perf_counter()
service=retrieval.Retriever(config)
print('INITIALIZATION SECONDS:',time.perf_counter()-start,flush=True)
# Compare the RAM snapshot with original SQLite for representative IDs.
import sqlite3
original=sqlite3.connect(Path(config['db']).resolve().as_uri()+'?mode=ro',uri=True)
for pid in ('1', str(len(service.vectors)//2), str(len(service.vectors))):
    sql='SELECT title,text FROM passages WHERE id=?'
    assert service.db.execute(sql,(pid,)).fetchone()==original.execute(sql,(pid,)).fetchone()
original.close()
assert service.db.execute('PRAGMA query_only').fetchone()[0]==1
assert not isinstance(service.vectors,np.memmap)
rows=json.loads(Path(config['tuning']).read_text())
questions=list(dict.fromkeys(r['question'] for r in rows))[:32]
assert len(questions)==32
for i in range(4):
    batch=questions[i*8:(i+1)*8]
    result=service.search(batch)
    assert result['new_queries']==8
    assert all(len(result['docs'][q])==10 for q in batch)
    print('NEW-QUERY BATCH:',json.dumps({k:v for k,v in result.items() if k!='docs'}),flush=True)
print('PASS: both stores in RAM; sampled passage equality; 32 distinct queries retrieved',flush=True)
