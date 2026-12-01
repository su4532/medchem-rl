Assay-budget curriculum (prepared; launch is conditional on completed probe)

Fork step35 control weights AND optimizer; retain original run independently.
Budget schedule: 10 -> 7 -> 5 -> 3 NEW assays, plus the supplied starting measurement.
Each group of eight has one budget. No assay penalty or early stopping added.
Use unchanged terminal gain + 5*elite reward, mean-centered advantages, and all completion tokens.
Check current budget and original3 every20 additional optimizer updates, 64 paired seeds each.
Reduce one stage when current-budget evaluation has at least16 elite hits out of64.
This25% threshold is an experimental heuristic, not an established optimum.
At most100 additional updates,200 groups,16 hours. If no elites occur in the completed
10-assay probe, do not launch this training run automatically.
Keep latest2 training checkpoints plus the five evaluated milestones.
All original/probe checkpoints remain protected.
