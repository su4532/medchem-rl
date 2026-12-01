"""Collect audit evidence into a readable report without touching frozen runs."""
import json
import re
from pathlib import Path

OUT=Path(__file__).resolve().parent
RUN=OUT.parent/'rl_tinker_fixed10pct_20261128'
read=lambda p:json.loads(p.read_text())
b=read(OUT/'behavior_summary.json');g=read(OUT/'additional_diagnostics.json')
w=read(OUT/'tensor_comparison.json');lp=read(OUT/'logprob_comparison.json')
m=read(OUT/'mechanics.json');curve=read(RUN/'learning-curve.json')['evaluations']
random=read(OUT/'random_controls.json')+read(OUT/'additional_random_controls.json')
lines=[
'Tinker RL setup and reward audit — November 29, 2026',
'',
'Conclusion',
'No implementation error was found in the reward calculation, advantage sign, token alignment, completion mask, optimizer execution, or sampler refresh. The strongest observed limitation is poor exploration: almost no training trajectories expose elite candidates. Coarse terminal credit and conservative optimization may add variance or slow learning, but their causal effect has not been isolated.',
'',
'Scope',
'Audited the completed fixed10% run from total update100 to200, using the free Inkling2 Mini model. The single ROR-gamma environment has80 compounds;8 total measurements include the supplied start, leaving7 new assays. There were100 groups of8 trajectories,800 training episodes, and64 evaluation seeds at each of four checkpoints. No production configuration or frozen source was changed; no new RL training was launched for this audit.',
'',
'Measured learning',
'Total updates | Evaluation episodes | Elite hits | Mean pActivity gain | Signed gain change from step100',
]
for r in curve:
    lines.append(f"{r['updates']} | {r['episodes']} | {r['elite_hits']} | {r['mean_pactivity_gain']:.6f} | {r['gain_change_from_fork']:+.6f}")
lines += [
'The final-minus-starting mean-gain difference is -0.079804, paired bootstrap95% interval[-0.209034,+0.049351]. This does not establish either improvement or a reliable decline. All checkpoint evaluations had0/64 elite hits;64 evaluations have limited resolution for success rates near1–3%. Comparisons concern this same training environment and start, not new-target generalization.',
'',
'Checks that passed',
'1. Independently recomputed every saved episode reward from exact activity values and measured IDs, and all100 group-centered advantage vectors. Reward is best exact measured pActivity minus starting pActivity, plus5 if any measured compound exceeds the GLOBAL elite threshold. The threshold is9.9318141383; the two elites have activities10.0 and10.408935393. No reward-sign or observed-best/global-best substitution was found.',
'2. The sole training success,group37/sample03, found an elite on its fifth new assay. It received reward7.9404143100 and advantage+5.2644959245. All14 generated turns, including their full private reasoning tokens, entered the loss. Restricting reasoning replay into later prompts did not discard that reasoning from training.',
f"3. Rebuilt the actual successful batch ({m['records']} records,{m['tokens']} completion tokens) and differentiated the frozen callback. Every token gradient matched the independent on-policy expectation -advantage/2048 with maximum error{m['max_gradient_error']}. Prompt gradients were zero and target shifting was correct. The SDK converts these derivatives to CE weights with the required minus sign.",
'4. All100 groups performed an optimizer update with a finite nonzero gradient. Every saved sampling-versus-training logprob guard had exactly zero discrepancy. The launcher publishes a fresh fixed snapshot before each group and restores optimizer state when continuing.',
f"5. Independently exported step100 and200 adapters: {w['summary']['all']['changed_tensors']}/{w['summary']['all']['tensors']} tensors changed; {w['summary']['all']['changed_fraction']:.9%} of scalar values changed. Delta L2={w['summary']['all']['delta_l2']:.8f}; max absolute delta={w['summary']['all']['max_abs_delta']:.8g}. Both exports were finite and their adapter configurations matched. A representative effective scaled B@A matrix changed by Frobenius norm{w['effective_update_example']['scaled_BA_difference_frobenius']:.8f}. Export dtype does not establish server training arithmetic dtype.",
f"6. Live rescoring of18 saved outputs ({lp['tokens']} tokens) on the two saved samplers changed{lp['changed_tokens']} token logprobs, mean absolute difference{lp['mean_abs_logprob_delta']:.8f} nats. The four step100-origin records reproduced their original logprobs exactly when rescored atstep100. This independently verifies an effective policy change; it is not a KL estimate or proof of improved behavior.",
'7. All1056 episodes completed their assay allowance. Training had36 corrected invalid actions but no terminal protocol/output-limit failures. The largest audited context was8558 tokens, far below65536. Frozen configuration and source hashes still match.',
'',
'Exploration diagnosis',
'Only1/800 training episodes succeeded(0.125%). Elite candidates appeared in selection menus in only3/800 episodes. At some branch choice an elite could have been exposed in234/800 episodes, so many opportunities were lost at the branch/distance decision before endpoint selection. Across5600 executed branch decisions, distance1/2/3 counts were3108/2397/95: only1.6964% were three-edge jumps. After the initial assay,98.3125% of branches used the best measured compound. The two elites are each five graph edges from the starting compound but can be reached in two assays with allowed multi-edge jumps; the seven-assay budget is not geometrically impossible.',
'',
'Random controls, each5000 episodes with the same start,legal actions and7-assay allowance; no hidden potency enters endpoint choice:',
'Policy | Elite hits | Elite rate | Mean pActivity gain',
]
for r in random:
    lines.append(f"{r['policy']} | {r['elite_hits']}/5000 | {r['elite_rate']:.4%} | {r['mean_gain']:.6f}")
lines += [
'The clean jump-distribution ablation holds the random branch/endpoint algorithms fixed: empirical model jump frequencies yield0.16% success, versus0.96% with equal probabilities for legal distances1/2/3. This establishes an exploration effect for these random policies, not a guaranteed6x improvement for the LLM. Other uniform policies achieve1.32–2.68%, illustrating dependence on how random legal actions are sampled. The model training sample pools changing policies; it is not a single stationary evaluation of step200.',
'',
'Reward and credit assignment: correct but potentially inefficient',
'In99/100 groups, the elite bonus is zero for every rollout. Those updates therefore optimize only the potency-gain component. Mixed numerical rewards and nonzero gradients do not mean that these groups contain evidence about recovering an elite. The dense component makes locally good nonelite outcomes trainable; whether it traps this model in local search needs a controlled ablation.',
'A single centered terminal reward is applied to every generated token in the entire trajectory. This is valid Monte Carlo policy-gradient credit, not a distinct counterfactual advantage for each assay. Here29.0047% of training completion tokens occurred after the trajectory last improved its best potency. The successful trajectory placed2417/10191 tokens(23.7170%) after its first elite, including two further assays. Already-earned reward thus adds noise to later action updates. Incremental rewards with a properly conditioned return-to-go baseline are a candidate variance reduction, not a proven fix.',
'Thinking spans contain88.9230% of training completion tokens. Training them is intentional and appropriate for a reasoning policy; it is not evidence of a broken mask. Conditional on a saved reasoning trace, its final JSON choice can already have probability close to1, so simply training only the final choice tokens is not an obvious repair.',
'',
'Optimization assessment',
'Group size8;mean-centered rewards without standard-deviation normalization;one optimizer step per group;token-summed PPO surrogate divided by2048;clip range[0.8,1.2];AdamW LR1e-5,beta1=.9,beta2=.999,eps1e-8,weight_decay0,gradient clip1;rank16 attention+MLP LoRA;no KL or entropy term. Sampling temperature1,top_p1,top_k-1,reasoning effort.2,max4096 output tokens per call.',
'The PPO ratio is exactly1 during the only on-policy backward pass, so PPO clipping does not activate. This is valid but gives the same initial gradient as the corresponding unclipped policy-gradient estimator. It does not provide a separate safeguard against an overly large optimizer step.',
f"Unclipped gradient norm ranged{g['gradient_norm']['min']:.6f}–{g['gradient_norm']['max']:.6f}, mean{g['gradient_norm']['mean']:.6f};{g['gradient_norm']['clipped_updates']}/100 updates exceeded1. Gradient clipping and LR should be tested separately. With Adam, clipping is not simply equivalent to multiplying the effective learning rate by the clip factor. No causal diagnosis of an LR problem follows from these logs.",
'The fixed token-sum normalization is not automatically a bug; blindly dividing by each trajectory length would change the objective. Mean-centering without std normalization also matches the current Tinker cookbook approach.',
'',
'Recommended next experiments, in priority order',
'1. Keep the7-new-assay evaluation budget fixed. First test broader branch/distance exploration in a bounded rollout comparison, reporting elite menu exposure as well as elite hits and mean gain. Use independent evaluation seeds and retain the existing policy as control. Externally forced random actions must not be trained as if sampled on-policy; mask those actions or implement valid off-policy corrections.',
'2. On a separate short fork, compare the current terminal reward estimator with incremental best-potency gains plus a one-time elite bonus, using return-to-go and an appropriate state/position baseline. Sum of incremental rewards must equal the current terminal objective; test that equality and no future-outcome leakage.',
'3. Once success signal is present, compare learning rates from the same starting checkpoint rather than assuming more unchanged updates will solve exploration. A small isolated overfit canary on known successful/unsuccessful trajectories can test learnability, but has not been run in this audit.',
'4. A binary-only reward ablation is not automatically helpful here: with the observed trajectories99/100 groups would have no advantage signal. An assay penalty also cannot change centered advantages while every episode spends the same fixed budget. STOP and cost changes would be a separate experiment, not a repair to this frozen run.',
'',
'Official implementation references',
'https://tinker-docs.thinkingmachines.ai/tinker/losses/custom/ — how custom-loss derivatives become an equivalent weighted-CE backward pass.',
'https://tinker-docs.thinkingmachines.ai/tutorials/advanced/rl-hyperparams/ — mean-centered group advantages without std normalization.',
'',
'Evidence files',
'scan.py,episode_diagnostics.json,group_diagnostics.json,behavior_summary.json,pool.json,successful_trace_actions.json',
'check_mechanics.py,mechanics.json,actual_batch_likelihood_audit.json',
'compare_weights.py,tensor_comparison.json,weights100/,weights200/',
'check_logprobs.py,logprob_manifest.json,logprob_records/,logprob_comparison.json,decision_token_logprobs.json',
'random_controls.json,branch_controls.py,additional_random_controls.json,additional_diagnostics.json,branch_preference.json',
]
formatted=[]
in_evidence=False
for line in lines:
    if line=='Evidence files':in_evidence=True
    if not line.startswith('https://') and not in_evidence:
        line=re.sub(r'(?<=[A-Za-z])(?=\d)', ' ', line)
        line=re.sub(r'([,;])(?=\S)', r'\1 ', line)
        line=re.sub(r'(?<=[A-Za-z])(?=[+(\[])', ' ', line)
        line=line.replace('L 2=', 'L2=').replace('atstep ', 'at step ')
        line=line.replace('effort.2', 'effort 0.2').replace('top_p 1', 'top_p=1').replace('top_k-1', 'top_k=-1')
    formatted.append(line)
(OUT/'REPORT.txt').write_text('\n'.join(formatted)+'\n')
print(str(OUT/'REPORT.txt'))
