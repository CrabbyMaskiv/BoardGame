# Fixed Q diagnostics

Run from Training in PowerShell. The first command needs a built Kernel and a new suite filename. The second reuses the saved observations and candidate order without starting the Kernel.

```powershell
$run027 = 'artifacts/learning/5v5-random-setup-027-roles'
python -B diagnose_q.py $run027 artifacts/new_suite.json.gz artifacts/new_results --capture-step 280000
python -B diagnose_q.py $run027 artifacts/q027_fixed.json.gz artifacts/q027_results
```

Supply a different run directory and output directory with the same suite to compare compatible models. Step zero loads the incoming checkpoint referenced by the manifest, if present. Use the same encoder and vocabulary. The output directory's report files are replaced on each run.

Capture follows the selected checkpoint against the random opponent with four seeds starting at eval_seed + 1000 and alternating sides. Each band has a cumulative quota of ten additional cases per game. Capture requires ordinary shooting, ordinary passing and a handler move. At most one case per band per game second is retained. The sample favours states reached by the capture policy and can include multiple decisions in one possession. Its frequencies are conditional on the sample and do not estimate live shot rates.

- summary.csv gives means per checkpoint and distance band in feet. The all row weights cases equally. delta_margin compares consecutive checkpoints.
- cases.csv contains one row per situation and checkpoint. shoot is the best ordinary shot, best_pass the best ordinary pass, and best_move the best handler move. margin subtracts the highest non-shot Q (including off-ball actions) from the highest shot Q including specialist shots. shot_selected uses the first maximum in candidate order.
- scores.jsonl.gz contains every Q in frozen candidate order. Use zero-based case and winner_index to look up suite['cases'][case]['actions'][winner_index]. The observation is stored beside actions.
- inputs.json records the suite content hash and checkpoint paths.

These are online network estimates of discounted return. Compare action differences within the same state before interpreting changes in absolute value. A preference change alone cannot establish a value estimation error.
