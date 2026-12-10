# Native PPO repeat and learning-rate probe

Repeat the specific 24-record single native PPO request that reduced heads
probability under a heads reward. Reuse its exact sample order, inputs,
advantages, and original checkpoint with optimizer state. Make one Adam
step and score heads/tails log odds on the published weights. Only if the
original and exact repeat both reverse direction, restore the same checkpoint
again and rerun with one-tenth the learning rate. Evaluate the smaller step
on the same prompt and retain all gradient and likelihood receipts.
