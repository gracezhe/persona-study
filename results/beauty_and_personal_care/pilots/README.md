# Pilots and tests (not part of the experiment)

Runs used to check the setup, choose settings, or that were replaced by a better design.
Don't use them for results. This folder is not in git (`results/*/pilots/` in `.gitignore`),
except where a folder was added on purpose with `git add -f`.

| Folder | What | Customers | Date |
|---|---|---|---|
| `discover_pilot_first1000_mixed` | First Modal run (setup check), old discover prompt | First 1,000 rows of the sample: dev **and test** mixed, so don't build anything from these phrases | 2026-12-05 |
| `prompt_test_old_dev200` | Discover prompt test, old prompt (`--prompt old`) | 200 dev (`--role dev --sample 200`, seed 0) | 2026-12-05 |
| `prompt_test_new_dev200` | Discover prompt test, new prompt (`--prompt new`) | Same 200 dev customers | 2026-12-05 |
| `sql_chain_pilot` | Can Quail chain AI.MAP through `string_agg` / `GROUP BY` CTEs in one SQL statement? Yes, all 3 versions worked | 40 dev phrases, 4 batches of 10 | 2026-12-05 |
| `method4_quail_bottom-up/tree_dev_seed*_explain` | Explain-only checks of the tree SQL: the first version (with `UNION ALL`) planned 15 AI steps instead of 5; the trace version plans 5 | 7,000 dev (plan only, no answers) | 2026-12-05 |
| `method4_group_oneshot_anchoring` | Method 4 step 2, first design (**rejected**): 14 batches x 12 candidates, one-shot merge to 8 (`--mode group`), merge prompts v1 and v2. 7 of the 8 final names were batch 1's names word for word (anchoring), and descriptions stayed 7-11 words. Replaced by the tree merge (`--mode tree`). Kept as evidence for the write-up. | 7,000 dev | 2026-12-05 |
| `method4_tree_v1_seeds_0_1_2` | Method 4 tree merge, prompt version **tree v1** (no expand step), seeds 0/1/2 at 16 batches + 8 and 32 batches with seed 0. All 5 passed the structure checks, but final descriptions were 11-20 words and the seed-0 list had two eco personas. Replaced by tree v2 (expand step, seed 2026). Raw GPU output in `tree_dev_raw_output.json`. | 7,000 dev | 2026-12-05 |

Outcome of the prompt test: Grace chose the new prompt (buying intent, 15 words).
Numbers for all of these are in the wiki, `next-steps.md`.
