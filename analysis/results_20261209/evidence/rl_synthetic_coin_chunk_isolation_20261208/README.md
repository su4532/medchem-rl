# Synthetic coin native PPO chunk isolation

Replay the heads-reward coin batch from the shared zero-update Inkling 2 Mini
weights and optimizer state. Probe the first native PPO request (24 records)
alone, the last request (8 records) alone, and both requests serially with
the 8-record request first. Use one Adam step per fresh training client,
matched learning rate and PPO configuration, and the original saved tokens,
reward-derived advantages, and behavior log probabilities. After each step,
publish weights and rescore the exact fixed heads/tails decision prefix.
