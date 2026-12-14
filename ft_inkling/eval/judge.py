"""One strict native invocation, equal budgets. Never execute model responses."""
import argparse,gzip,hashlib,json,os,re,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from restore import MODEL,REV,WEIGHTS,check,sha
TASKS=json.loads((D/'tasks.json').read_bytes());TOOLS=json.loads((D/'tools.json').read_bytes())
SEEDS=[1701,1702,1703]
HEADER='<|message_model|>'; CALL='<|content_invoke_tool_json|>'; END='<|end_message|>'; STOP='<|content_model_end_sampling|>'
SYSTEM='Use exactly one declared tool. Supply only the requested arguments. Do not add prose or use shell commands.'

def unique(pairs):
    if len(dict(pairs))!=len(pairs): raise ValueError('duplicate JSON key')
    return dict(pairs)

def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def score(raw,task):
    if re.search('[\u2800-\u28ff]',raw):return 'glyph'
    raw=re.sub(r'^<\|message_model\|><\|content_thinking\|>(?:(?!<\|).)*<\|end_message\|>','',raw,count=1,flags=re.S)
    mat=re.fullmatch(r'<\|message_model\|>(\w+)<\|content_invoke_tool_json\|>(\{(?:(?!<\|).)*\})<\|end_message\|><\|content_model_end_sampling\|>',raw,re.S)
    if not mat:return 'wire'
    try:
        got=json.loads(mat[2],object_pairs_hook=unique)
        if type(got)!=dict or set(got)!={'name','args'} or mat[1]!=got['name'] or type(got['args'])!=dict:return 'wire'
        if got['name']!=task[1]:return 'tool'
        return 'pass' if canonical(got['args'])==canonical(task[2]) else 'args'
    except (ValueError,RecursionError):return 'wire'

def prompt(tok,task):
    messages=[dict(role='system',content=SYSTEM),dict(role='user',content=task[0])]
    return tok.apply_chat_template(messages,tools=TOOLS,reasoning_effort='low',add_generation_prompt=True,tokenize=False)

def selftest(tok):
    def validate(value,spec):
        kind=spec['type']
        check(type(value) is {'boolean':bool,'integer':int,'string':str,'array':list,'object':dict}[kind],'type')
        if kind=='object':
            check(set(spec['required'])<=set(value)<=set(spec['properties']),'argument names')
            for k,v in value.items():validate(v,spec['properties'][k])
        if kind=='integer':check(spec.get('minimum',value)<=value<=spec.get('maximum',value),'integer bounds')
        if kind=='array':
            check(spec.get('minItems',0)<=len(value)<=spec.get('maxItems',len(value)),'array bounds')
            for x in value:validate(x,spec['items'])
    specs={x['function']['name']:x['function']['parameters'] for x in TOOLS}
    norm=lambda s:' '.join(re.findall(r'\w+',s.casefold().replace('_',' ')))
    src=gzip.decompress((D.parent/'data/documents.jsonl.gz').read_bytes()).decode()
    train=norm(src);denied=0
    check(len(TASKS)==len(set(x[0] for x in TASKS))==16,'case duplicates')
    for t in TASKS:
        text,name,args=t;spec=specs[name];validate(args,spec)
        words=norm(text).split();check(len(words)>=8 and not any(' '.join(words[i:i+8]) in train for i in range(len(words)-7)),'shared prompt 8-gram')
        check(canonical(args) not in src and norm(canonical(args)) not in train,'argument duplicate')
        msgs=[dict(role='system',content=SYSTEM),dict(role='user',content=text),dict(role='assistant',content='',tool_calls=[dict(type='function',function=dict(name=name,arguments=args))])]
        rendered=tok.apply_chat_template(msgs,tools=TOOLS,reasoning_effort='low',tokenize=False);q=prompt(tok,t);check(rendered.startswith(q),'template boundary');gold=rendered[len(q):]
        check(score(gold,t)=='pass','template output')
        bad=[gold+gold,HEADER+'<|content_thinking|>'+gold,'done '+gold,gold[:-1],gold.replace('"args":','"args":{},"args":'),gold.replace(CALL,CALL+'!'),gold.replace(name,'made_up'),gold.replace('"args":','"args":false,"oops":')]
        for k,v in args.items():
            broken={**args,k:canonical(v)}
            bad.append(HEADER+name+CALL+canonical(dict(name=name,args=broken))+END+STOP)
        for sample in bad:check(score(sample,t)!='pass','false acceptance');denied+=1
    return dict(mode='fixture checks only; no inference',positive=len(TASKS),negative=denied,shared_prompt_8grams=0,duplicate_argument_sets=0)

def evaluate(tok,path):
    import torch,halo.models
    from transformers import AutoModelForImageTextToText as Auto
    stamp=json.loads((path/'ft_provenance.json').read_bytes())
    check(stamp['base']==MODEL and stamp['revision']==REV and stamp['adapter'] in ('base',WEIGHTS),'unknown weights')
    model,info=Auto.from_pretrained(str(path),local_files_only=True,dtype=torch.bfloat16,device_map='cuda',output_loading_info=True)
    check(not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),'incomplete checkpoint')
    model.eval();runs=[]; tok.padding_side='left';tok.pad_token_id=199999
    inputs=tok([prompt(tok,t) for t in TASKS],return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
    for seed in SEEDS:
        torch.manual_seed(seed)
        with torch.inference_mode():
            y=model.generate(**inputs,do_sample=True,temperature=0.2,top_p=1.0,top_k=0,max_new_tokens=192,eos_token_id=200006,pad_token_id=199999)
        rows=[]
        for ids,t in zip(y[:,inputs.input_ids.shape[1]:].tolist(),TASKS,strict=True):
            if 200006 in ids:ids=ids[:ids.index(200006)+1]
            raw=tok.decode(ids,skip_special_tokens=False);rows.append(dict(result=score(raw,t),tokens=len(ids),output_hash=hashlib.sha256(raw.encode()).hexdigest()))
        runs.append(dict(seed=seed,correct=sum(r['result']=='pass' for r in rows),cases=rows))
    return dict(model=stamp,metric='strict native call fraction',score=sum(r['correct']for r in runs)/(len(SEEDS)*len(TASKS)),runs=runs)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--self-test',action='store_true');g.add_argument('--model',type=Path)
    a=p.parse_args();start=time.monotonic()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    check(hashlib.sha256(tok.chat_template.encode()).hexdigest()=='53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc','template')
    result=selftest(tok) if a.self_test else evaluate(tok,a.model)
    result.update(tasks=sha(D/'tasks.json'),tools=sha(D/'tools.json'),elapsed_s=round(time.monotonic()-start,3));print(json.dumps(result))
