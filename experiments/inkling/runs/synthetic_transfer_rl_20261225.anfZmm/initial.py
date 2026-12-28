from policy import *

guard = lock("initial")
data = setup()
log("first_group_start", access=check())
s = tinker.ServiceClient(
    display_name="Synthetic RL | initial rollouts", user_metadata={"experiment": D.name}
)
try:
    sc = s.create_sampling_client(base_model=FREE).result(timeout=240)
    rollout(sc, train_specs(data, 0), "train/00", "training-1")
except BaseException:
    s.close("errored").result(timeout=90)
    raise
else:
    s.close("success").result(timeout=90)
