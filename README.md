# MedChem RL

Source snapshot of the CSE 599J medicinal chemistry project by Douglas Lin, Dhanasri Prabhu, Shayaan Uddin, and Aditya Shah.

[Current protocol decisions](PROTOCOL_DECISIONS.md) records the November 22–26 updates: fresh-call multiturn episodes with one saved sentence per decision, exact 1–3-step graph actions, and environments with a certified best-versus-P95 potency gap greater than 3×. It also specifies the 5% measurement budget, elite-recovery objective, and the differences between the benchmark and RL pilot. Read this before designing a new experiment; the implementation-status section identifies which pieces are present in this source snapshot.

The initial import contains the 374 files marked as code in the November 18, 2026 Klone deployment manifest. Their bytes were verified against the recorded SHA-256 hashes. The source directory, owned by Douglas Lin, is `/gscratch/scrubbed/dlin26/medchem-rl`. This repository's Git history begins with the import.

[START_HERE.txt](START_HERE.txt) contains the deployment instructions. It is a plain-text copy of the deployment README. The datasets, private manifests, structures, runtime environments, and experiment outputs referenced there live on Klone. Running data-dependent experiments requires those inputs.
