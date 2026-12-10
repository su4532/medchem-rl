# RL environment lessons for future benchmark work

Persisted November 13, 2026 at Douglas's request after inspecting a released
MiMo V2.6 task and independent online research. Detailed evidence, publication
limits and search logs are in
the research report (`../research/2026-11-13-mimo-environment/REPORT.txt`).
The runnable example is described in
the viewer README (`../output/mimo-environment-viewer-20261113/README.txt`).
These are engineering practices, not evidence that they improve medicinal
chemistry performance. Preserve frozen experiments and label new protocols.

1. **Make the contract explicit.** Separate evaluator-owned state, observations,
   legal actions, state transitions, reward, and terminal reasons. Log the actual
   serialized input. Distinguish visible rationales from hidden model reasoning;
   do not call a reconstructed transcript an observed model request.
2. **Keep private outcomes private.** Reveal activity through valid assay actions.
   Keep unmeasured outcomes, evaluator data, private provenance and score logic
   outside model-visible messages/files/errors. Exclude AGENTS instructions from
   new benchmark model inputs and verify the wire payload. A viewer's private
   tab is an inspection feature, not a security boundary for untrusted agents.
3. **Keep the requested action space authoritative.** All unmeasured neighbors
   of the starting or assayed compounds remain legal, plus STOP. Merely displaying
   a compound does not unlock its neighbors. Validate IDs against current state;
   specify invalid-action feedback and whether it spends a budget. Preserve
   rejected attempts as evidence. Repeated transport delivery must not silently
   charge twice for one committed assay.
4. **Expose budget and classify endings.** For a task defined by a fixed assay
   budget, exhaustion and STOP terminate the task. API errors, worker crashes,
   and external timeouts are separate interruptions; missing evaluations must
   not silently become policy reward zero. State whether token/turn caps are task
   conditions or runner limits. Do not blindly retry mutations after lost replies.
5. **Validate intended success and known failure.** Use independent trusted
   solutions, empty/random controls, reachable-budget/oracle diagnostics, malformed
   actions, repeated actions, and adversarial shortcuts. Confirm actual state
   changes rather than relying on final prose. Test that every claimed invariant
   is checked. Hardening must retain valid alternative solution routes.
6. **Pin reset and replay.** Record data/graph versions, start state, protocol,
   seeds, candidate order, observations, actions, charges and final state. Reset
   mutable world state, not just the conversation. Replay and compare relevant
   state, not only final score; specify what hidden state was not checked. Keep
   nominal deterministic evaluation separate from fault/recovery stress tracks.
7. **Audit the implemented reward.** Check aggregation keys, gates, normalization,
   error masks and observation-versus-reward timing. Metadata and comments can
   disagree with executable code. Avoid treating partial diagnostics as full
   task success. Monitor verifier failures separately from agent performance.
8. **Keep claims within the experiment.** Target/reference names may supply prior
   knowledge. Reference-context ablations alone do not establish new-target
   generalization. Separate instance, scaffold/series, target, difficulty and
   interface shifts as appropriate; use matched masks/relabeling/order controls
   without changing scientific semantics. Do not claim a universal best interface
   or remove valid actions based on an unisolated negative-transfer result.

The selected MiMo task illustrates both useful interfaces and incomplete tests:
its instruction names the target category; its tool and two deterministic checks
accept a reused weekday; its history check does not cover unrelated databases;
its points/tier metadata differs from weight/gate fields consumed by the sidecar.
The independent critic reproduced two counterexamples on disposable copies.
This is why a prestigious release is a reference to inspect, not a certificate
of correctness. Full LLM-judged reward was not computed in the viewer.
