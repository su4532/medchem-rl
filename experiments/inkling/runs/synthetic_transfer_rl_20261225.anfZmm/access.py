import os, tinker, json, importlib.metadata
from pathlib import Path
from datetime import datetime, timezone

FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def check():
    c = tinker.RestClient()
    model = next(
        x
        for x in c.get_server_capabilities().result(timeout=45).supported_models
        if x.model_name == FREE
    )
    assert model.trainable and model.sampleable and model.max_context_length == 65536
    u = tinker.AdminClient().get_current_checkpoint_storage_usage().result(timeout=45)
    n = sum(x.checkpoint_count for x in u.data)
    size = sum(x.size_bytes for x in u.data)
    assert (
        u.effective_rate_usd_per_gigabyte_month == 0
        and n + 6 < 100
        and size + 18 * 10**9 < 96 * 10**9
    )
    return dict(
        utc=datetime.now(timezone.utc).isoformat(),
        available=model.model_dump(mode="json"),
        storage_count=n,
        storage_size=size,
        rate=u.effective_rate_usd_per_gigabyte_month,
        versions={
            p: importlib.metadata.version(p)
            for p in ("tinker", "torch", "tml-renderers", "numpy")
        },
        overrides={
            k: k in os.environ for k in ["TINKER_API_KEY", "TINKER_CREDENTIAL_CMD"]
        },
    )


if __name__ == "__main__":
    s = json.dumps(check())
    print(s)
    Path("live.json").write_text(s + "\n")
