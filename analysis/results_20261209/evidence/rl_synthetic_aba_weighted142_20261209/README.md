# ABA weighted sequence reward

This arm uses the same selected prompt, shared initial weights and optimizer, 8 updates, 8 samples per group, seed schedule, and 48 paired evaluation seeds as the equal-weight partial-credit run. It independently samples the same seeds on the free Inkling 2 Mini route.

The sole behavioral change is the terminal sequence reward. Correct letters at positions 1, 2, and 3 contribute 1, 4, and 2 respectively, divided by 7. Invalid outputs get zero. The existing leave-one-out baseline emits one advantage for the sequence. All three generated tokens receive that same advantage.

The primary comparison is exact ABA match at update 8, together with direct sequence probability and per-position accuracy. The comparison uses the earlier equal-weight run as the control.
