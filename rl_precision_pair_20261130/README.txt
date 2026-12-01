Matched continuation: checkpoint 100 -> 200 in FP16 and FP32

User clarification: "just continue from 100 but pair with fp32 and 16".
Both branches start from identical adapter AND AdamW state, preserving the
existing gain + 5*elite training objective, prompts, five targets, and seeds.
100 further successful updates per arm. Homogeneous-reward groups do not count
as optimizer updates. The initial optimizer has 105 lifetime steps: five older
binary pilot steps plus the 100 shaped updates used for milestone numbering.

FP16 uses CUDA autocast and GradScaler; trainable LoRA and optimizer tensors
remain FP32. FP32 disables TF32. No silent precision fallback or relaxation of
the frozen replay checks. Full completion tokens participate in the loss;
subsequent prompts retain only actions and one-sentence rationales.

Both final adapters use the frozen 50-episode BF16 evaluation protocol with
matched seeds. Report pass@8 (first eight seeds per target), episode hit rate,
pActivity gain, and matched trajectory changes against each other and step 100.
This is one paired continuation seed on the five training targets.

Code and initial input hashes: protocol.json, frozen-source-checksums.json,
initial-checksums.json, operations/bundle-manifest.json.
The frozen parent source directory is copied without edits.

AWS parent prefix:
s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-precision-pair-20261130-v1
Each branch has /fp16 or /fp32, /live-status.json, /results/progress.json,
/results/training/train/group-*/metrics.json, /results/evaluation-summary.json,
/checkpoints/latest.tar (atomic resumable weights+optimizer+scaler), and
/artifacts/snapshot-receipt.json after full archive readback verification.

Launch records are operations/{fp16,fp32}/aws-run.json.
The source bundle was frozen before dispatch. Local deployment tooling was
subsequently hardened for absent AMI shutdown timers and same-GPU capacity
fallback to g7e.4xlarge. All second-instance attempts failed for capacity in all
three offered AZs; they created no instances. Both arms now use the SAME
g7e.2xlarge, sequentially, and eight CPU threads. No host-size confound applies.
These orchestration changes do not modify model or training code.

Remote workers train, evaluate, checkpoint, archive, and shut down using the
instance role, independent of the Mac's AWS login. The systemd service
medchem-fp16-after-fp32.service waits for the FP32 launcher's complete exit,
verifies its archive, resets the shutdown bound to 24 hours, then launches FP16
in /opt/medchem-precision-pair-fp16 using the same immutable bundle and original
checkpoint 100. It resolves only launcher workdir/venv paths. Original scientific
sources remain byte-identical. Status is /queue-status.json under the pair prefix.
The original per-branch local finalizer was stopped to prevent cleanup between
the two arms. operations/finalize_pair.py owns shared cleanup, retrieves both
results, explicitly terminates the instance, and verifies root-volume deletion.
The shared cleanup receipt is operations/cleanup.json.
The unrelated rumifold Spot instance must not be touched.

When both evaluations finish, the last remote branch produces /analysis/results.json.
Additional numerical/timing audit, from the project root:
pilot/.venv/bin/python rl_precision_pair_20261130/operations/analyze_numerics.py
This only downloads committed metrics, audits the adapter/update chain, and
reports memory, timing, replay errors, gradient norms, and loss-scaler backoffs.
Check actual EC2 states and archive receipts before claiming either completion
or cleanup. Do not relaunch a recorded branch without inspecting its existing
instance, SSM command, checkpoint, and results.
