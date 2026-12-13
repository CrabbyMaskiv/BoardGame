# Submitting team defensive foci with `proceed`

This change affects Kernel's TrainingBridge and the Python training layer only. Core, skills, colliders, buffs, the turn engine, ordinary console commands, and the file snapshot interface remain unchanged.

Training no longer offers separate `focus`, `HelpDefenseSkill`, or `GambleStealSkill` actions on defense. A `proceed` plan must cover every defender on the court in one submission.

```json
{
  "action_id": "proceed",
  "actor": null,
  "parameters": {
    "defense_foci": [
      {"side": 1, "index": 0, "Mark": true, "BoxOut": false, "Help": false, "Gamble": false},
      {"side": 1, "index": 1, "Mark": false, "BoxOut": true, "Help": true, "Gamble": false}
    ]
  }
}
```

This example requires team 1 to be defending and player 1 to have an available help defense skill. Enabling Help or Gamble requires the corresponding skill. All switches must be JSON booleans. Missing or duplicate players, opponents, unknown fields, and unsupported activations invalidate the entire plan before any player state changes.

The bridge calls `SetDefenseFocus` for Mark and BoxOut, then the existing skill `Use` and `Refresh` methods for Help and Gamble so collision regions and buffs stay in sync. It then runs `proceed`. The entire operation takes one environment step and returns one reward. Refresh and expiry rules still apply. Earlier moves use the existing foci until `proceed` applies the plan.

Omit `defense_foci` to advance with current settings. Only the defense may supply a plan and it must be complete. Training generates complete plans. With at most six selectable bits it enumerates every combination. Otherwise it tries the current settings, all valid bits off or on, individual bit flips, and 32 random joint plans. This limits exponential growth without guaranteeing a global optimum.

Training observations add `action_semantics=proceed_focus_v1` and a `focus_plan` parameter description to `feasible`. Console files still describe standalone `focus` commands. The two interfaces share the same underlying rules.

Encoding version 2 retains 2,784 state features and expands actions from 79 to 104 features. Each of five appended player slots holds `[present,Mark,BoxOut,Help,Gamble]`. An omitted plan encodes the current configuration exactly as an explicit submission would. Padded slots have `present=0`. The parameter mask gains a `defense_foci` column.

The first QNetwork layer now accepts 2,888 inputs, up from 2,863. The network has 772,609 parameters. Training and replay scoring reject old 79-feature checkpoints. Existing experiments remain untouched. Viewing old trajectories requires no new model.

The change was tested without starting a new training run. Run `dotnet build` in Kernel, then start a fresh model in Training.

```powershell
python learn.py --output-dir artifacts/learning/proceed-focus-001 --steps 24000 --epsilon-start 0.8 --epsilon-end 0.3 --epsilon-decay-steps 24000 --checkpoint-every 4000
```

Do not pass a legacy `latest.pt` to this command. Migrating old weights requires a separate, verifiable procedure to expand the input layer.
