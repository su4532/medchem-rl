"""Check retry gradients against an independent FP32 model and preserve base bytes."""
import copy
import json
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM
import train


def main():
    torch.manual_seed(7)
    base=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=48,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        attention_dropout=0.,pad_token_id=0,eos_token_id=2)).bfloat16()
    model=get_peft_model(base,LoraConfig(r=4,lora_alpha=8,lora_dropout=0.,
        target_modules='all-linear',task_type='CAUSAL_LM'))
    reference=copy.deepcopy(model).float()
    for m in (model,reference):
        m.train();m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        m.enable_input_require_grads()
    prompt=[1,3,4];completion=[7,8,2]
    old=train.token_logps(reference,prompt,completion).detach()
    train.surrogate(train.token_logps(reference,prompt,completion),old,.75,256).backward()
    expected={n:p.grad.clone() for n,p in reference.named_parameters() if p.requires_grad}
    original={n:(p.dtype,p.detach().clone(),id(p)) for n,p in model.named_parameters()}
    original_buffers={n:(b.dtype,b.detach().clone(),id(b)) for n,b in model.named_buffers()}
    record=dict(input_ids=prompt,output_ids=completion,sampling_logps=old.tolist())
    original_logps=train.token_logps
    def injected(m,p,c):
        values=original_logps(m,p,c)
        return values+2 if m.get_input_embeddings().weight.dtype==torch.bfloat16 else values
    train.token_logps=injected
    try:
        _,diagnostic=train.backward_record(model,record,.75,256)
        assert diagnostic['precision']=='fp32_retry'
        assert all(torch.allclose(p.grad,expected[n],atol=1e-7,rtol=1e-5)
                   for n,p in model.named_parameters() if p.requires_grad)
        assert any(p.grad.abs().sum()>0 for p in model.parameters() if p.requires_grad)
        model.zero_grad(set_to_none=True)
        bad=dict(record,sampling_logps=(old-2).tolist())
        try:
            train.backward_record(model,bad,.75,256)
            raise AssertionError('The original audit thresholds were bypassed')
        except RuntimeError as exc:
            assert 'persists at FP32' in str(exc)
        assert all(p.grad is None for p in model.parameters())
    finally:
        train.token_logps=original_logps
    for n,p in model.named_parameters():
        dtype,values,identity=original[n]
        assert p.dtype==dtype and id(p)==identity and torch.equal(p.detach(),values),n
    for n,b in model.named_buffers():
        dtype,values,identity=original_buffers[n]
        assert b.dtype==dtype and id(b)==identity and torch.equal(b.detach(),values),n
    print(json.dumps(dict(status='passed',checks=['FP32 reference gradient equality',
        'no gradient from rejected BF16 forward','checkpoint recomputation stays FP32',
        'strict audit thresholds remain enforced','parameter bytes, dtypes and identities restored',
        'exception path restores base precision','buffer bytes, dtypes and identities restored'])))


if __name__=='__main__':main()
