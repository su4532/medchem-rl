"""Read-only live provider check of the saved training and inference states."""

from api import *


def confirm():
    state = read("resume.json")
    rest = tinker.RestClient()
    result = {}
    for kind in ["training", "sampler"]:
        p = state[kind]
        mid = p.split("/")[2]
        run = rest.get_training_run(mid).result(timeout=90)
        assert run.base_model == FREE and not run.corrupted and run.lora_rank == 8
        cp = rest.list_checkpoints(mid).result(timeout=90).checkpoints
        (entry,) = [e for e in cp if e.tinker_path == p]
        assert not entry.public and entry.expires_at > datetime.now(timezone.utc)
        result[kind] = entry.model_dump(mode="json")
    result["account_check"] = check()
    write("verified/checkpoints.json", result)
    log(
        "checkpoints_verified",
        training=state["training"],
        sampler=state["sampler"],
        expires=result["sampler"]["expires_at"],
    )


if __name__ == "__main__":
    confirm()
