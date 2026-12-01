"""Regression tests for matched-FP32 likelihoods and strict rejection."""
import copy
import json
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config,Qwen3ForCausalLM,GenerationConfig
from train_parent import backward_record,token_logps


def main():
    torch.manual_seed(20261127)
    model=get_peft_model(Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=32,
        intermediate_size=48,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,attention_dropout=0.,pad_token_id=0,eos_token_id=2)),
        LoraConfig(r=4,lora_alpha=8,lora_dropout=0.,target_modules='all-linear',task_type='CAUSAL_LM'))
    model.eval()
    prompts=[[1,3,4],[1,8,9,10,11]]
    ids=torch.tensor([[0,0]+prompts[0],prompts[1]])
    with torch.no_grad():
        generated=model.generate(input_ids=ids,attention_mask=ids.ne(0).long(),
            generation_config=GenerationConfig(do_sample=True,temperature=1.,top_p=1.,top_k=0,
                max_new_tokens=8,pad_token_id=0,eos_token_id=2,use_cache=True,
                return_dict_in_generate=True,output_scores=True))
    model.train();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    for lane,prompt in enumerate(prompts):
        completion=generated.sequences[lane,5:].tolist()
        if 2 in completion:completion=completion[:completion.index(2)+1]
        sampled=[generated.scores[i][lane].float().log_softmax(-1)[v].item() for i,v in enumerate(completion)]
        record=dict(input_ids=prompt,output_ids=completion,sampling_logps=sampled)
        model.zero_grad(set_to_none=True)
        _,diagnostic=backward_record(model,record,.75,256)
        assert diagnostic['precision']=='fp32' and diagnostic['max']<1e-5
        assert sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)>0
        model.zero_grad(set_to_none=True)
        broken=copy.deepcopy(record);broken['sampling_logps'][-1]-=2
        try:backward_record(model,broken,.75,256)
        except RuntimeError as exc:assert 'Matched-FP32' in str(exc)
        else:raise AssertionError('Corrupted probabilities bypassed the strict guard')
        assert all(p.grad is None for p in model.parameters())
    print(json.dumps(dict(status='passed',checks=['cached padded FP32 sampling equals isolated full-prefix training',
        'both independently reset decisions receive gradients','FP32 guard rejects corrupt log probabilities before backward'])))


if __name__=='__main__':main()
