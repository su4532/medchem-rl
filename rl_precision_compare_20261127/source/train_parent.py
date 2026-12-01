"""On-policy, terminal-reward GRPO with isolated per-turn likelihood records.

No external model API: this directly samples and trains the pinned open weights.
One optimizer update per fresh group. Old prompt tokens are always loss-masked.
The loss uses a fixed token scale, never a per-turn/trajectory length divisor.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from environment import Episode, InvalidAction, SYSTEM, canonical, digest, parse, save

HERE = Path(__file__).resolve().parent


def token_logps(model, prompt, completion):
    """Only the completion is scored, with exactly its original prompt/prefix."""
    ids = torch.tensor([prompt+completion], device=model.device)
    # Retain the position predicting the first generated token through EOS.
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                   logits_to_keep=len(completion)+1).logits[:, :-1, :].float()
    target = ids[:, len(prompt):]
    return -F.cross_entropy(logits.transpose(1, 2), target, reduction="none").squeeze(0)


def surrogate(logps, old, advantage, denominator, clip=.2):
    ratios = (logps-old).exp()
    return -torch.minimum(ratios*advantage, ratios.clamp(1-clip, 1+clip)*advantage).sum()/denominator


def advantages(rewards):
    mean = sum(rewards)/len(rewards)
    return [r-mean for r in rewards]


@contextlib.contextmanager
def fp32_base(model):
    """Raise frozen base precision through backward, preserving LoRA/optimizer tensors."""
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    changed=[]
    changed_buffers=[]
    try:
        for p in model.parameters():
            if not p.requires_grad and p.is_floating_point() and p.dtype != torch.float32:
                dtype=p.dtype
                p.data=p.data.float()
                changed.append((p,dtype))
        for module in model.modules():
            for name,buffer in module.named_buffers(recurse=False):
                if buffer.is_floating_point() and buffer.dtype != torch.float32:
                    module._buffers[name]=buffer.float()
                    changed_buffers.append((module,name,buffer))
        yield
    finally:
        for module,name,buffer in reversed(changed_buffers): module._buffers[name]=buffer
        for p,dtype in reversed(changed): p.data=p.data.to(dtype=dtype)


def backward_record(model, record, advantage, denominator):
    old=torch.tensor(record['sampling_logps'],device=model.device)
    logps=token_logps(model,record['input_ids'],record['output_ids'])
    err=(logps.detach()-old).abs()
    diagnostic=dict(mean=float(err.mean()),max=float(err.max()),precision='fp32' if model.get_input_embeddings().weight.dtype == torch.float32 else 'bf16')
    if diagnostic['mean']<=.05 and diagnostic['max']<=1.:
        loss=surrogate(logps,old,advantage,denominator)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward()
        return float(loss.detach()),diagnostic
    # Discard the failed forward before changing frozen parameter dtypes. No
    # gradient from that attempt has been accumulated. Restore BF16 only after
    # checkpoint recomputation/backward finishes; trainable tensors stay FP32.
    del logps,err
    if diagnostic['precision']=='fp32':
        raise RuntimeError('Matched-FP32 sampling/teacher-forcing mismatch: '+json.dumps(diagnostic))
    raw=diagnostic
    with fp32_base(model):
        logps=token_logps(model,record['input_ids'],record['output_ids'])
        err=(logps.detach()-old).abs()
        diagnostic=dict(mean=float(err.mean()),max=float(err.max()),precision='fp32_retry',
                        bf16_mean=raw['mean'],bf16_max=raw['max'])
        print(json.dumps(dict(event='precision_retry',turn=record.get('turn'),
              sampling_lane=record.get('sampling_lane'),**diagnostic)),flush=True)
        if diagnostic['mean']>.05 or diagnostic['max']>1.:
            raise RuntimeError('Sampling/teacher-forcing mismatch persists at FP32: '+json.dumps(diagnostic))
        loss=surrogate(logps,old,advantage,denominator)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward()
        value=float(loss.detach())
        del logps,err,loss
    return value,diagnostic


def state_hash(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad:
            h.update(name.encode()); h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def sync(output):
    prefix = os.environ.get("RUN_S3_PREFIX")
    if prefix:
        import subprocess
        subprocess.run(["aws", "s3", "sync", str(output), prefix+"/results/", "--only-show-errors"], check=True)


def seed_all(seed):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class Runner:
    def __init__(self, args):
        self.args, self.output = args, args.output
        self.output.mkdir(parents=True, exist_ok=True)
        self.panel = json.loads((HERE/"panel/manifest.json").read_text())
        self.rows = self.panel["environments"]
        self.data = {}
        for row in self.rows:
            path = HERE/"panel"/row["file"]
            assert digest(path) == row["sha256"]
            self.data[row["environment_id"]] = json.loads(path.read_text())
        spec = json.loads((HERE/"model.json").read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])
        if self.tokenizer.pad_token_id is None: self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        # Use the same FP32 arithmetic for cached sampling and full-prefix training.
        # Disabling TF32 keeps the full-precision audit meaningful on CUDA.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        base = AutoModelForCausalLM.from_pretrained(spec["model_id"], revision=spec["revision"],
            dtype=torch.float32, attn_implementation="sdpa", device_map={"": 0})
        base.config.use_cache = False
        checkpoint = self.output/"checkpoint"
        if not checkpoint.exists() and (self.output/"checkpoint.previous").exists():
            (self.output/"checkpoint.previous").rename(checkpoint)
        self.completed_groups = 0
        if checkpoint.exists():
            self.model = PeftModel.from_pretrained(base, str(checkpoint/"adapter"), is_trainable=True)
        else:
            seed_all(args.seed)
            self.model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0., target_modules="all-linear", task_type="CAUSAL_LM"))
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=args.learning_rate, weight_decay=0.)
        if checkpoint.exists():
            state = torch.load(checkpoint/"optimizer.pt", map_location="cpu", weights_only=False)
            self.optimizer.load_state_dict(state["optimizer"])
            self.completed_groups = state["completed_groups"]
            metadata=json.loads((checkpoint/'metadata.json').read_text())
            assert metadata['completed_groups']==self.completed_groups
            assert metadata['adapter_sha256']==state_hash(self.model)
        self.generation = GenerationConfig(do_sample=True, temperature=1., top_p=1., top_k=0,
            repetition_penalty=1., max_new_tokens=args.max_new_tokens, use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True, output_scores=True)
        self.behavior_version = self.completed_groups
        spec.update(trainable_parameters=sum(p.numel() for p in self.params),
                    total_parameters=sum(p.numel() for p in self.model.parameters()))
        config = dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, model=spec,
            panel_sha256=digest(HERE/"panel/manifest.json"),
            sampling="Synchronous batches of up to eight independent trajectories, one RNG stream per batch; seed and lane recorded; exact full-vocabulary log probabilities retained.",
            objective="Terminal shaped GRPO: best exact pActivity gain + 5 * elite hit; within-start mean-centered advantages, no std scaling or KL, clip .2, one update per group, fixed loss divisor G*256.",
            likelihood="Full vocabulary temperature 1, no top-k/top-p truncation; both sampling and teacher forcing use FP32 with TF32 disabled. Exact prompt tokens and sampled log probabilities retained; original mean .05 / max 1 nat audit thresholds remain enforced.",
            sources={p.name:digest(p) for p in HERE.glob("*.py")},
            cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), torch_version=torch.__version__)
        lineage=json.loads((HERE/'lineage.json').read_text())
        config['lineage']=lineage
        if not (self.output/'experiment.json').exists():
            assert self.completed_groups==lineage['inherited_completed_groups']
            assert state_hash(self.model)==lineage['parent_adapter_sha256']
        if (self.output/"experiment.json").exists():
            assert json.loads((self.output/"experiment.json").read_text()) == config, "Frozen experiment drift"
        else: save(self.output/"experiment.json", config)
        self.deadline = time.monotonic()+args.wall_hours*3600

    def check_time(self):
        if time.monotonic() > self.deadline:
            raise TimeoutError("Bounded run deadline; saved episodes and completed groups are resumable")

    def decision_batch(self, observations):
        self.check_time()
        messages_batch=[];prompts=[]
        for observation in observations:
            messages=[dict(role="system",content=SYSTEM),dict(role="user",content=canonical(observation))]
            prompt=self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=True)
            if not isinstance(prompt,list):prompt=prompt["input_ids"]
            if len(prompt)+self.args.max_new_tokens>self.args.max_sequence_tokens:
                raise RuntimeError("Context guard: full prompt cannot fit; infrastructure interruption, not reward zero")
            messages_batch.append(messages);prompts.append(prompt)
        self.tokenizer.padding_side="left"
        inputs=self.tokenizer.pad({"input_ids":prompts},padding=True,return_tensors="pt").to(self.model.device)
        width=inputs["input_ids"].shape[1]
        self.model.eval();started=time.monotonic()
        with torch.no_grad():
            output=self.model.generate(**inputs,generation_config=self.generation)
            generated=output.sequences[:,width:]
            sampled=torch.stack([F.log_softmax(scores.float(),dim=-1).gather(1,generated[:,i:i+1]).squeeze(1)
                                 for i,scores in enumerate(output.scores)],dim=1).cpu().tolist()
            tokens=generated.tolist()
        seconds=time.monotonic()-started;records=[]
        for i,completion in enumerate(tokens):
            ended=self.tokenizer.eos_token_id in completion
            if ended:completion=completion[:completion.index(self.tokenizer.eos_token_id)+1]
            records.append(dict(messages=messages_batch[i],input_ids=prompts[i],output_ids=completion,
                sampling_logps=sampled[i][:len(completion)],text=self.tokenizer.decode(completion,skip_special_tokens=True),
                ended_with_eos=ended,behavior_version=self.behavior_version,batch_seconds=seconds,
                generation_batch_size=len(prompts),left_padding_tokens=width-len(prompts[i])))
        del output,inputs,generated
        return records

    def decision(self,observation):
        return self.decision_batch([observation])[0]

    def episode_batch(self,row,seed,folders):
        if all((f/"result.json").exists() for f in folders):
            results=[json.loads((f/"result.json").read_text()) for f in folders]
            assert all(r["seed"]==seed and r["behavior_version"]==self.behavior_version for r in results)
            return results,[[json.loads(p.read_text()) for p in sorted(f.glob("turn-*.json"))] for f in folders]
        # If a batch was interrupted, archive every partial/completed lane and
        # reproduce the entire batch with its original seed and behavior policy.
        for folder in folders:
            if folder.exists() and list(folder.glob("turn-*.json")):
                archive=self.output/"interrupted-episodes"/folder.relative_to(self.output);attempt=1
                while archive.with_name(archive.name+f"-attempt-{attempt}").exists():attempt+=1
                archive=archive.with_name(archive.name+f"-attempt-{attempt}")
                archive.parent.mkdir(parents=True,exist_ok=True);folder.rename(archive)
            folder.mkdir(parents=True,exist_ok=True)
        seed_all(seed)
        envs=[Episode(row,self.data[row["environment_id"]]) for _ in folders]
        records=[[] for _ in folders];feedback=[[] for _ in folders];rejected=[0]*len(folders)
        results=[None]*len(folders)
        while any(not ep.terminal for ep in envs):
            active=[i for i,ep in enumerate(envs) if not ep.terminal]
            observations=[]
            for i in active:
                obs=envs[i].observation(feedback[i]);obs["response_token_limit"]=self.args.max_new_tokens
                observations.append(obs)
            generated=self.decision_batch(observations)
            for i,obs,record in zip(active,observations,generated):
                ep=envs[i];record.update(turn=len(records[i]),observation=obs,sampling_lane=i,batch_seed=seed)
                if not record["ended_with_eos"]:
                    record["error"]="output_limit";ep.ending="output_limit"
                else:
                    try:
                        action=parse(record["text"]);ep.step(action);record["action"]=action
                        rejected[i]=0;feedback[i]=[]
                    except InvalidAction as exc:
                        rejected[i]+=1;record["error"]=str(exc)
                        feedback[i].append(dict(error=str(exc),remaining_corrections=3-rejected[i]))
                        if rejected[i]==3:ep.ending="protocol_failure"
                records[i].append(record);save(folders[i]/f"turn-{len(records[i])-1:03d}.json",record)
                if ep.terminal:
                    result=dict(environment_id=row["environment_id"],target=row["target"],seed=seed,
                        sampling_lane=i,behavior_version=self.behavior_version,**ep.score(),turns=len(records[i]),
                        output_tokens=sum(len(x["output_ids"]) for x in records[i]))
                    save(folders[i]/"result.json",result);results[i]=result
                    print(json.dumps(dict(event="episode",folder=str(folders[i]),**result)),flush=True)
        assert all(r is not None for r in results)
        return results,records

    def checkpoint(self, completed):
        staging=self.output/"checkpoint.tmp"; current=self.output/"checkpoint"; old=self.output/"checkpoint.previous"
        if staging.exists(): shutil.rmtree(staging)
        self.model.save_pretrained(staging/"adapter")
        torch.save(dict(optimizer=self.optimizer.state_dict(),completed_groups=completed),staging/"optimizer.pt")
        save(staging/"metadata.json",dict(completed_groups=completed,adapter_sha256=state_hash(self.model)))
        if old.exists(): shutil.rmtree(old)
        if current.exists(): current.rename(old)
        staging.rename(current)
        self.completed_groups=completed
        sync(self.output)

    def train_group(self, index):
        row=self.rows[index%5]; self.behavior_version=index
        results,episodes=self.episode_batch(row,self.args.seed+100000+index*100,
            [self.output/"train"/f"group-{index:03d}"/f"sample-{sample:02d}" for sample in range(self.args.group_size)])
        rewards=[r["reward"] for r in results]; adv=advantages(rewards)
        self.optimizer.zero_grad(set_to_none=True)
        before=state_hash(self.model); delta=0.; losses=[]; discrepancy=[]
        grad_norm=0.; mixed=len(set(rewards))>1
        if mixed:
            self.model.train()
            for advantage,records in zip(adv,episodes):
                for record in records:
                    self.check_time()
                    loss,diagnostic=backward_record(self.model,record,advantage,self.args.group_size*256)
                    losses.append(loss);discrepancy.append(diagnostic)
            grad_norm=float(torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True))
            if grad_norm == 0: raise RuntimeError("Mixed reward group unexpectedly has zero gradient")
            old_params=[p.detach().clone() for p in self.params]
            self.optimizer.step()
            delta=math.sqrt(sum(float((p.detach()-old).float().square().sum()) for p,old in zip(self.params,old_params)))
            del old_params
        after=state_hash(self.model)
        if mixed and (before==after or delta==0): raise RuntimeError("Optimizer did not change the adapter")
        if not mixed and before!=after: raise RuntimeError("Zero-advantage group changed the adapter")
        metric=dict(group=index,target=row["target"],rewards=rewards,advantages=adv,mixed=mixed,
            optimizer_step=mixed,gradient_norm=grad_norm,parameter_delta_l2=delta,adapter_before=before,
            adapter_after=after,loss=sum(losses),likelihood_discrepancy=discrepancy,
            precision_retries=sum(x.get('precision')=='fp32_retry' for x in discrepancy))
        save(self.output/"train"/f"group-{index:03d}"/"metrics.json",metric)
        self.checkpoint(index+1)
        print(json.dumps(dict(event="group",**{k:v for k,v in metric.items() if k!="likelihood_discrepancy"})),flush=True)

    def evaluate(self, phase):
        self.behavior_version=0 if phase=="baseline" else self.completed_groups
        # Baseline remains the original base even if resuming after training.
        context=self.model.disable_adapter() if phase=="baseline" else contextlib.nullcontext()
        with context:
            for ri,row in enumerate(self.rows):
                for offset in range(0,self.args.eval_repeats,self.args.group_size):
                    seed=self.args.seed+(2000000 if phase=="baseline" else 3000000)+ri*1000+offset
                    self.episode_batch(row,seed,[self.output/phase/row["environment_id"]/f"sample-{rep:02d}"
                        for rep in range(offset,min(offset+self.args.group_size,self.args.eval_repeats))])
                    sync(self.output)

    def run(self):
        if not (self.output/"fit-probe.json").exists():
            seed_all(self.args.seed+9000000)
            row=self.rows[0]; ep=Episode(row,self.data[row["environment_id"]])
            # Exercise the largest initial selection shell without using potency.
            option=max(((o["compound_id"],k) for o in ep.options() for k in o["available_exact_jumps"]),
                       key=lambda bk:len(ep.shell(ep.to_node[bk[0]],bk[1])))
            ep.step(dict(action="branch",branch_compound_id=option[0],exact_jumps=option[1],rationale="Compatibility probe."))
            observation=ep.observation();observation["response_token_limit"]=self.args.max_new_tokens
            record=self.decision(observation);save(self.output/"fit-probe-turn.json",record)
            self.model.train();self.optimizer.zero_grad(set_to_none=True)
            before=state_hash(self.model)
            logps=token_logps(self.model,record["input_ids"],record["output_ids"])
            old=torch.tensor(record["sampling_logps"],device=logps.device)
            diff=(logps.detach()-old).abs()
            assert float(diff.mean())<=.05 and float(diff.max())<=1., "Real-model sampling likelihood mismatch"
            surrogate(logps,old,1.,256).backward()
            norm=float(torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True))
            assert norm>0 and state_hash(self.model)==before
            self.optimizer.zero_grad(set_to_none=True)
            save(self.output/"fit-probe.json",dict(status="passed",input_tokens=len(record["input_ids"]),
                output_tokens=len(record["output_ids"]),ended_with_eos=record["ended_with_eos"],gradient_norm=norm,
                likelihood_mean_abs=float(diff.mean()),likelihood_max_abs=float(diff.max()),
                peak_memory_bytes=torch.cuda.max_memory_allocated(),weights_unchanged=True))
            del logps,old,diff,record
            sync(self.output)
        if not (self.output/"checkpoint").exists(): self.checkpoint(0)
        self.evaluate("baseline")
        for index in range(self.completed_groups,self.args.groups): self.train_group(index)
        self.evaluate("final")
        self.model.save_pretrained(self.output/"final-adapter")
        save(self.output/"complete.json",dict(status="complete",groups=self.completed_groups,
             final_adapter_sha256=state_hash(self.model)))
        sync(self.output)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--groups",type=int,default=25)
    p.add_argument("--group-size",type=int,default=8)
    p.add_argument("--eval-repeats",type=int,default=20)
    p.add_argument("--seed",type=int,default=20261126)
    p.add_argument("--learning-rate",type=float,default=1e-5)
    p.add_argument("--max-new-tokens",type=int,default=4096)
    p.add_argument("--max-sequence-tokens",type=int,default=32768)
    p.add_argument("--wall-hours",type=float,default=6.5)
    args=p.parse_args()
    torch.set_num_threads(min(8,os.cpu_count() or 1))
    runner=None
    try:
        runner=Runner(args); runner.run()
    except BaseException as exc:
        save(args.output/"interruption.json",dict(type=type(exc).__name__,error=str(exc),
             completed_groups=None if runner is None else runner.completed_groups))
        sync(args.output)
        raise


if __name__=="__main__": main()
