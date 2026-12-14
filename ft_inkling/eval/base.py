"""Materialize the unadapted base via the same Halo BF16 gather, into an empty local path."""
from pathlib import Path
import sys, json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from restore import MODEL,REV,check

def main(dest):
    check(not dest.exists(),'destination must not exist')
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.checkpoint.parallel.context import CheckpointContext
    from halo.checkpoint.parallel.ep import save_ep_gathered_checkpoint
    parallel=ParallelismConfig(world_size=1,gpus_per_node=1,use_grouped_gemm=True)
    model,tok=load_distributed_model(MODEL,parallel,revision=REV,trust_remote_code=False)
    ctx=CheckpointContext(model=model,parallelism_config=parallel,has_ep_layers=True,toolkit_fsdp2=False,
            accelerate_manages_fsdp=False,is_save_rank=True,max_shard_size='4GB',save_sharded_ep=False,
            has_expert_lora=False,cp_wrapper=None,tokenizer=None,training_checkpoint=True)
    save_ep_gathered_checkpoint(ctx,str(dest));tok.save_pretrained(str(dest))
    (dest/'ft_provenance.json').write_text(json.dumps(dict(base=MODEL,revision=REV,adapter='base')))

if __name__=='__main__':main(Path(sys.argv[1]))
