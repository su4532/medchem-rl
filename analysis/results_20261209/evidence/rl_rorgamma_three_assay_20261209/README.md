# RORγ three-assay PPO

Start from base Inkling 2 Mini on the free Tinker route with a fresh rank-8 attention/MLP adapter. Reset to three recorded RORγ assay histories in rotation and give each rollout exactly three new assays. Evaluate a fourth history that is excluded from optimizer updates. All four histories come from archived successful RORγ trajectories and share the 406-compound graph. Every history has three to five unrecovered elites and permits three elite hits within the budget. The histories can overlap in measured compounds. This is a same-pool learning check.

Each reset replays the original legal assay decisions before giving Inkling the full one-hop frontier, the assay ledger, and the same canonical 518-residue sequence used in the parent run. The exact assay construct is unverified. Oracle choices and unrecovered elite labels are private.

Train with one group of eight fresh rollouts per PPO update. Each newly assayed elite earns 1/16. Undiscounted reward-to-go and the same-assay leave-one-out baseline supply completion-token advantages. Training uses Tinker's native PPO with pipeline depth 4 and the original likelihood guard. The run targets 30 optimizer updates and uses 54 rollout groups as a bound if returns become constant.

Evaluate base Inkling and updates 10, 20 and 30 on eight paired seeds per history. Report new distinct elites, recall over all 16 elites, protocol endings, and paired differences. Show the fourth history separately in the per-history results. These are seed replicates on one environment.

- `results/preflight.json` records prompt lengths and feasibility. The full rendered public inputs are in `results/preflight`.
- `results/progress.json` and `results/training-state.json` record active work and the latest recoverable optimizer state.
- `results/evaluation/update-*/summary.json` holds evaluations and `results/report.json` the final learning curve.
- Each rollout retains its request, raw response, replayed action and rewards in compressed JSON.
