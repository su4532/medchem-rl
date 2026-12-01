# Multienv trajectory and exact model I/O viewer

Serve the checked-in static files from the repository root:

```sh
python3 -m http.server 8000 --directory viewers/multienv/dist
```

Open `http://localhost:8000/?run=irak4-50&view=io&step=1&v=wire-v2`.
The run selector includes IRAK4 efflux at separate 10% and 50% assay caps and
the Menin 10% pilot. The model I/O view includes the supplied messages in
order, roles, native tool schemas, exact forwarded request bodies, recorded
function arguments, final provider response objects, and response streams.
Each run also has a `model-io.zip` download. Internal reasoning omissions are
explicitly labeled. Provider-internal prompts are not available in the logs.

Switch to **Trajectory & assays** to inspect the chemical graph, purchased
assays, and independently scrolling decision log. Evaluator-only labels require
the curator toggle and were not provided to the rollout model.

`tools/` contains the static exporters; `wire-export-validation.json` records
the byte and receipt checks for all 293 model calls. Original run evidence is
retained under the repository's `output/multienv-*` directories. No model calls
are required to view or export the saved evidence.

The `.openai/hosting.json` file preserves the existing private Sites project
binding. The GitHub copy is ordinary source, without a nested Git checkout.
