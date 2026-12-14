"""Restore the actual hybrid, not a PEFT-only approximation. No downloads, training or upload."""
import argparse, hashlib, json, os
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
HOME=Path(__file__).resolve().parent
MODEL='thinkingmachines/Inkling-2-Mini'
REV='fcd43a4241eb71e9f56f5f4d4bb125438cc613d9'
WEIGHTS='481c85fcc165af62878dec40d2f7537dfe79398e26cc5c95284daf36ce3f0418'
ATTN=['q_proj.linear','k_proj.linear','v_proj.linear','o_proj.linear','o_proj.gate_proj','relative_position_bias.linear']

def check(ok,why):
    if not ok: raise ValueError(why)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def restore(merge=None):
    import torch, halo.models
    from unittest.mock import patch
    from transformers import AutoConfig, AutoModelForImageTextToText
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from trl import SFTConfig
    from halo.distributed.expert_parallel.parallelize import apply_ep_layers
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.peft_setup import (configure_adapter_training, build_peft_model,
        apply_expert_lora_trainability, verify_adapters_trainable, split_expert_lora_targets)
    from safetensors import safe_open
    ad=HOME/'resume_adapter';src=ad/'adapter_model.safetensors';config=ad/'adapter_config.json'
    check(sha(src)==WEIGHTS and sha(config)=='275fbc583da30d34d1f5d70a4cdd1f0ca362e9c804683bd1fdb8f1d25d08a235','wrong adapter')
    c=json.loads(config.read_bytes());check(c['peft_type']=='LORA_WITH_EP_EXPERT_LORA' and c['revision']==REV and c['base_model_name_or_path']==MODEL,'adapter family')
    recipe=HOME/'sft.yaml';check(sha(recipe)=='07eb32f75c63aad4e4cfe057d563de1b11b616e5a6f4fed630d98af898b0291d','recipe changed')
    parser=HaloArgumentParser((SFTScriptArguments,SFTConfig,ModelArguments,ParallelismArguments))
    values=parser.load_values([str(recipe)])
    args,train,m,dist=parser.parse_dict({**values,'use_cpu':merge is None})
    spec=split_expert_lora_targets(m)
    check(m.model_revision==REV and m.lora_target_modules==ATTN and sorted(spec.projections)==['down','gate','up'] and spec.r==32 and spec.scaling==2,'adapter targets')
    check(dist.merge_expert_lora_on_save and dist.use_grouped_gemm and train.max_steps==345 and train.seed==8902,'recipe mismatch')
    parallel=ParallelismConfig(world_size=1,gpus_per_node=1,use_grouped_gemm=True,expert_lora=spec,merge_expert_lora_on_save=True)
    def attach(base):
        pc=configure_adapter_training(args,base,m)
        model,_=build_peft_model(base,pc,train)
        apply_expert_lora_trainability(model);verify_adapters_trainable(model)
        return model
    if merge is None:
        cfg=AutoConfig.from_pretrained(MODEL,revision=REV,local_files_only=True)
        with torch.device('meta'),patch('halo.distributed.expert_parallel.moe_layer.layer.current_device',return_value=torch.device('meta')):
            base=AutoModelForImageTextToText.from_config(cfg,dtype=torch.bfloat16,attn_implementation='eager')
            apply_ep_layers(base,parallel.ep_config());model=attach(base)
        # Allocate the real 812M adapter slots only. A NaN sentinel exposes any skipped copy.
        for name,p in list(model.named_parameters()):
            if not p.requires_grad:continue
            check('lora_' in name and ('.mlp.' in name or '.self_attn.' in name),'unexpected trainable '+name)
            owner,attr=name.rsplit('.',1)
            setattr(model.get_submodule(owner),attr,torch.nn.Parameter(torch.full_like(p,float('nan'),device='cpu')))
        # Compatibility with the newer CPU-only build of PyTorch. No FSDP on one device.
        from torch.distributed.fsdp._fully_shard import _fsdp_state
        if not hasattr(_fsdp_state,'disable_if_config_true'):
            with patch.object(_fsdp_state,'disable_if_config_true',_fsdp_state._dynamo_disable,create=True):
                import halo.distributed.fsdp
    else:
        check(not merge.exists(),'merge destination must not exist')
        from halo.model_loading.parallel.loader import load_distributed_model
        base,tok=load_distributed_model(MODEL,parallel,revision=REV,trust_remote_code=False)
        model=attach(base)
    from halo.checkpoint.parallel.adapters import restore_adapters
    check(restore_adapters(str(ad),model,is_cp_mode=False),'no weights restored')
    attention=experts=slots=0;keys=set();unique=set();active=0
    with safe_open(src,framework='pt',device='cpu') as f,torch.no_grad():
        for name,p in model.named_parameters():
            if not p.requires_grad:continue
            check(not p.is_meta,'missing storage')
            if '.self_attn.' in name:
                key=name.replace('.default.weight','.weight');attention+=p.numel()
            else:
                check('.mlp.' in name,'base unexpectedly trainable')
                key=name.replace('.mlp.','.mlp.experts.').replace('_lora_','.lora_');experts+=p.numel()
            saved=f.get_tensor(key);keys.add(key)
            check(saved.dtype==torch.bfloat16 and torch.equal(p.detach().cpu(),saved) and torch.isfinite(saved).all().item(),key)
            if saved.ndim==3:
                check(saved.shape[0]==128,'expert dimension');slots+=128
                unique.add(key.split('.layers.')[1].split('.')[0]);active+=int(saved.flatten(1).ne(0).any(1).sum())
        check(set(f.keys())==keys and len(keys)==384 and len(unique)==24,'tensor coverage')
    check((attention,experts)==(19562496,792723456),'unexpected parameter count')
    if merge is not None:
        from halo.checkpoint.parallel.context import CheckpointContext
        from halo.checkpoint.parallel.ep import save_ep_gathered_checkpoint
        from halo.checkpoint.parallel.save import select_checkpoint_saver
        ctx=CheckpointContext(model=model,parallelism_config=parallel,has_ep_layers=True,toolkit_fsdp2=False,
            accelerate_manages_fsdp=False,is_save_rank=True,max_shard_size='4GB',save_sharded_ep=False,
            has_expert_lora=True,cp_wrapper=None,tokenizer=None,training_checkpoint=True)
        check(ctx.merges_expert_lora and select_checkpoint_saver(ctx) is save_ep_gathered_checkpoint,'unsafe merge')
        save_ep_gathered_checkpoint(ctx,str(merge));tok.save_pretrained(str(merge))
        (merge/'ft_provenance.json').write_text(json.dumps(dict(base=MODEL,revision=REV,adapter=WEIGHTS)))
    return dict(adapter_sha256=WEIGHTS,mode='full merge' if merge else 'real CPU adapter slots / meta base / no inference',
                tensors_restored_equal_finite=len(keys),attention_parameters=attention,expert_parameters=experts,
                layers=len(unique),expert_matrix_slices=slots,nonzero_expert_matrix_slices=active)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--merge',type=Path)
    a=p.parse_args()
    if not a.merge:os.environ['CUDA_VISIBLE_DEVICES']=''
    print(json.dumps(restore(a.merge),indent=2))
