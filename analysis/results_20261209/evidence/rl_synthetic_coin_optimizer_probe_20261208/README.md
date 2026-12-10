# Native PPO optimizer-step diagnostic

Use the exact 32 saved coin decisions, heads reward, initial weights, and Adam
state from the positive control. No new proof-of-concept training samples are
generated. Probe the same conditional one-token heads log odds from the
published checkpoint after each new variant's single optimizer step.

First preserve the two backward chunks and submit them serially, awaiting
the first gradient response before sending the second request. If the
rewarded token's log odds fail to increase past the original 0.001 threshold,
repeat with one backward request containing all 32 records. If that still
fails, repeat the single-backward variant with Adam learning rate reduced
tenfold. Every variant independently restores the shared initial checkpoint.
