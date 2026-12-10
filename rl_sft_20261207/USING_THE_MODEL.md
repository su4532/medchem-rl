# Using the oracle-SFT Inkling-2-Mini checkpoints

LoRA (rank 16, attention + MLP) on `thinkingmachines/Inkling-2-Mini`, trained with
one round of value-filtered best-of-n distillation (see `RESULTS.md`).

| Name | Tinker sampler path | Held-out NLL |
|---|---|---|
| oracle-sft-epoch1 | `tinker://0da2f171-f0e7-5c38-b9e9-7a4fb87fdc4a:train:0/sampler_weights/sft-epoch1-sampler` | 0.7300 |
| oracle-sft-epoch2 | `tinker://0da2f171-f0e7-5c38-b9e9-7a4fb87fdc4a:train:0/sampler_weights/sft-epoch2-sampler` | 0.7123 |

Base NLL on the same held-out oracle actions: 1.1576. Elite-recall validation of
epoch 1 is in progress; do not quote a recall number for these checkpoints until
`RESULTS.md` records it.

## Live sampling via Tinker (no GPU needed)

Requires your own Tinker API key and the checkpoint to be published by its owner
(`python rl_sft_20261207/publish_samplers.py`).

```python
import tinker
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

client = tinker.ServiceClient().create_sampling_client(
    model_path='tinker://0da2f171-f0e7-5c38-b9e9-7a4fb87fdc4a:train:0/sampler_weights/sft-epoch1-sampler')
r = renderers.Inkling2(effort=0.05)            # the effort the model was trained with
messages = [{'role': 'system', 'content': '...'}, {'role': 'user', 'content': '...benchmark observation...'}]
spans, _ = r.render_for_completion(chat.MessageList.from_openai_chat_dicts(messages))
out = client.sample(prompt=token_spans_to_tinker_model_input(spans), num_samples=1,
                    sampling_params=tinker.SamplingParams(max_tokens=4096, temperature=1.0, stop=r.stop())).result()
print(r.tokenizer.decode(out.sequences[0].tokens))
```

For exact benchmark prompts, use `render()` in
`rl_rtg_sweep_20261204/source/provider.py`, which is what produced training and
evaluation inputs.

Use the benchmark's own environment code (`rl_rtg_sweep_20261204/source/environment.py`)
to produce observations; the model was trained on exactly those prompts.

## Self-hosting

Adapters (both epochs) are in the private Hugging Face repo
`AdityaShah/inkling2-mini-medchem-oracle-sft` (ask Aditya for access).

### Self-hosting notes

The base model is public (Apache-2.0) with an official vLLM recipe. A Hugging Face
format adapter export is produced by `export_weights.py`; whether vLLM applies
this adapter to the model's expert layers is being tested on Hyak and will be
recorded here.
