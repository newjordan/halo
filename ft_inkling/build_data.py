"""Re-render the curated messages; reproduce both splits and every trained label. Offline only."""
import argparse, collections, gzip, hashlib, json, os, random, re, tarfile
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import pyarrow as pa
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import render_jinja_template

HOME=Path(__file__).resolve().parent
DATA=HOME/'data'

def need(condition,reason):
    if not condition: raise ValueError(reason)

def digest(b): return hashlib.sha256(b).hexdigest()

def encode(doc,tok,jinja):
    texts,spans=render_jinja_template([doc['messages']],tools=doc['tools'],chat_template=jinja,
        return_assistant_tokens_mask=True,reasoning_effort=doc['reasoning_effort'])
    raw=texts[0]; enc=tok.encode(raw,add_special_tokens=False);ids=enc.ids
    need(digest(raw.encode())==doc['sha256'] and len(ids)==doc['tokens'],'native format drift')
    need(tok.decode(ids,skip_special_tokens=False)==raw,'lossy tokenizer')
    labels=[-100]*len(ids);offsets=enc.offsets
    need(len(spans[0])==doc['assistant_turns'],'turn count')
    for lo,hi in spans[0]:
        a,b=enc.char_to_token(lo),enc.char_to_token(hi-1)
        need(offsets[a][0]==lo and offsets[b][1]==hi and ids[a]==200001 and ids[b]==200006,'turn boundaries')
        need(not re.search('[\u2800-\u28ff]',raw[lo:hi]),'unexpected glyph in loss')
        labels[a:b+1]=ids[a:b+1]
    target=[n for n in labels if n!=-100]
    need(len(target)==doc['supervised'] and labels[0]==-100 and labels[-1]==200006,'label count')
    if doc['arm']!='wire':
        text=doc['messages'][-1]['content']
        need(text.startswith('```html\n') and text.endswith('\n```') and digest(text[8:-4].encode())==doc['source_sha256'],'HTML identity')
    if len(ids)<=8192 and len(target)<=4096:
        return [(ids,labels)]
    first=next(i for i,y in enumerate(labels) if y!=-100)
    need(labels[first:]==target,'discontinuous long answer')
    chunks=[]
    for a in range(first,len(ids),4096):
        start=max(0,a-4096);end=min(a+4096,len(ids))
        chunks.append((ids[start:end],[-100]*(a-start)+ids[a:end]))
    need([x for _,ys in chunks for x in ys if x!=-100]==target,'label replay')
    return chunks

def rebuild(tokenizer,output=None):
    evidence=json.loads((HOME/'evidence/run.json').read_bytes())
    source=DATA/'documents.jsonl.gz'; archive=DATA/'baked.tar.gz'
    need(digest(source.read_bytes())==evidence['source_sha256'] and digest(archive.read_bytes())==evidence['dataset_sha256'],'source digest')
    need(digest(tokenizer.read_bytes())=='7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6','tokenizer revision')
    tok=Tokenizer.from_file(str(tokenizer))
    with tarfile.open(archive,'r:gz') as tf:
        meta=json.load(tf.extractfile('baked/metadata.json'));jinja=meta['rendered_chat_template']
        need(digest(jinja.encode())=='53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc','template revision')
        rows=[];sizes=collections.Counter();docs=collections.Counter()
        with gzip.open(source,'rt',encoding='utf8') as f:
            for line in f:
                item=json.loads(line);arm=item['arm'];docs[arm]+=1
                for ids,labels in encode(item,tok,jinja):
                    need(len(ids)<=8192 and labels[0]==-100,'sequence length')
                    rows.append((arm,ids,labels));sizes[arm]+=1
        need(docs==dict(showcase=15,craft=53,wire=318) and sizes==dict(showcase=131,craft=128,wire=318),'source mix')
        random.Random(8901).shuffle(rows)
        sanity=rows.pop(next(i for i,r in enumerate(rows) if r[0]=='wire'))
        train=[r for r in rows for _ in range(5 if r[0]=='wire' else 1)]
        random.Random(8902).shuffle(train)
        need(len(train)==1844 and all(a=='wire' for a,_,_ in train[1840:]),'trim drift')
        train=train[:1840];need(all(r[1]!=sanity[1] for r in train),'sanity in train')
        if output:output.mkdir(parents=True,exist_ok=False)
        for split,batch in [('train',train),('test',[sanity])]:
            name=f'baked/{split}/data-00000-of-00001.arrow'
            expected=pa.ipc.open_stream(tf.extractfile(name).read()).read_all()
            actual=pa.Table.from_pydict({'input_ids':[r[1] for r in batch], 'labels':[r[2] for r in batch],
                           'attention_mask':[[1]*len(r[1]) for r in batch]},schema=expected.schema)
            need(actual.equals(expected,check_metadata=True),split+' Arrow mismatch')
            if output:
                dest=output/split;dest.mkdir()
                with pa.ipc.new_stream(str(dest/Path(name).name),actual.schema) as writer:
                    writer.write_table(actual,max_chunksize=1000)
                for fn in ('dataset_info.json','state.json'):
                    (dest/fn).write_bytes(tf.extractfile('baked/'+split+'/'+fn).read())
        if output:
            for fn in ('dataset_dict.json','metadata.json'):(output/fn).write_bytes(tf.extractfile('baked/'+fn).read())
    total=0;counts=collections.Counter();seen=collections.Counter();steps=evidence['steps']
    need(len(steps)==345,'step count')
    for i,(arm,x,y) in enumerate((train*2)[:345*8],1):
        total+=len(x);counts[arm]+=len(y)-y.count(-100);seen[arm]+=1
        if i%8==0:
            r=steps[i//8-1];need((r['step'],r['inputs'],r['labels'])==(i//8,total,sum(counts.values())),'counter drift')
    return dict(documents=docs,train=len(train),sanity=1,steps=len(steps),inputs=total,labels=sum(counts.values()),by_arm=counts,consumed_rows=seen,approved_pages=68,assistant_braille=0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('tokenizer',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();print(json.dumps(rebuild(args.tokenizer,args.output),indent=2))
