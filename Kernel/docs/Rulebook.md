# Basketball board game rulebook

## 1. Introduction

### 1.1. Components

- A whiteboard printed with a regulation basketball court. A scale of 1:70 works well.
- Round player pieces showing team, jersey number, and facing direction.
- A slightly smaller round piece for the ball.
- A ruler and markers.
- One completed player card per player (see section 2.1).
- Pencils or other erasable pens.
- At least two six-sided dice. Checks in section 1.2.1 also use a twenty-sided die.

### 1.2. Basic concepts

#### 1.2.1. Checks

A check determines whether an action succeeds. Roll a twenty-sided die (1d20) and apply the modifiers for the action and the player's skills. The check succeeds if **roll + modifiers ≥ difficulty**. Otherwise it fails. Each point of modifier changes the chance of success by five percentage points within the die's range.

#### 1.2.2. Contests

For opposed actions, each side rolls two six-sided dice (2d6), adds them together, and applies its modifiers. The higher total wins. Reroll ties until one side wins.

A margin of **8 or more** gives the winner a **critical success** and the loser a **critical failure**. A smaller margin gives an ordinary success and an ordinary failure. Unless specified, success and failure include both ordinary and critical results.

In a contest of A's X vs. B's Y, player A uses the modifiers for ability X and player B uses those for ability Y.

#### 1.2.3. Distance

All distances in feet refer to a full-size court. Use the board scale to convert them to measurements on the board.

## 2. Players

### 2.1. Player cards

Record each player's maximum stamina (1–99), all skills, and the following integer ratings. The recommended rating range is 0–5.

| Ability | What it affects |
| --- | --- |
| Shooting | Shot accuracy |
| Reach | Blocks and rebounds |
| Lateral Quickness | On-ball and help defense |
| Strength | Post play on both ends, boxing out, fighting through screens, and challenging shots |
| Ball Handling | Passing and dribbling |
| Speed | Running and driving |

Add the relevant rating to the modifier for a check or contest. For example, a player with Shooting 2 adds 2 to a shooting check.

### 2.2. Movement

Each player may move once per turn along a straight line or a gentle curve. Each action point (AP) buys 2 feet of movement.

Represent a **speed marker** with an arrow. A player with this marker can move only in the indicated direction, travels 4 feet per AP, and gains +1 Speed.

Mark **imbalance** beside a piece as −X. At the start of that player's turn, deduct X AP and clear the imbalance.

Unless a rule says otherwise, a player faces the direction of their last movement.

### 2.3. Defensive assignments

Each defender chooses one opponent to guard. Multiple defenders may guard the same player. Switching assignments costs 1 AP on the defender's turn. If A guards B, B is A's assigned opponent.

### 2.4. Stamina

Actions consume stamina. When remaining stamina falls to one third of maximum or less, rounded down, apply −1 to all checks and contests. At zero stamina the penalty becomes −2.

## 3. Action types

| Section | Ability | Actions |
| --- | --- | --- |
| 3.1 | Shooting | Free throw, layup, floater, midrange shot, three-pointer |
| 3.2 | Reach | Rebound, challenge a shot |
| 3.3 | Lateral Quickness | Stay with an opponent, disrupt a pass or dribble |
| 3.4 | Strength | Post contest, hold position, fight for position |
| 3.5 | Ball Handling | Protect the ball, pass |
| 3.6 | Speed | Accelerate, change direction, stop, move off the ball |

## 4. Game sequence

### 4.1. Opening tip

Each team chooses one player for the jump ball at center court. The winner of a rebounding contest gains possession.

### 4.2. Starting a possession

After a jump ball, an opponent's basket, or an inbound pass, the offense chooses how to start.

- **Half-court offense.** Place offensive players anywhere on the court, with the ball handler near midcourt. The defense then assigns matchups and places its players. Start the shot clock at 16 seconds.
- **Fast break.** Leave both teams in place and start taking turns immediately. Start the shot clock at 24 seconds.

### 4.3. Offense and defense

Each turn represents one second of game time. At the start, every player recovers 1 stamina. The offense acts first, followed by the defense.

**Offensive phase.** Each offensive player has 5 AP. The ball handler may move, shoot, pass, or use a skill. Use a skill tagged **Gather** after catching the ball and before dribbling, or after dribbling if the player gives up the right to dribble again. Each off-ball player may move, spend 1 AP to set a screen and choose a facing direction, or use a skill.

During dribbling or off-ball movement, spend 1 stamina per maneuver plus 1 AP on offense or 2 AP on defense.

- **Accelerate** to gain a speed marker if you have none.
- **Change direction** to turn an existing marker.
- **Stop** to remove an existing marker.

**Defensive phase.** Each defender starts with the highest AP expenditure by any single offensive player this turn, with a minimum of 2 AP. Defenders may move, use a skill, or attempt a block if their assigned opponent has the ball and chose to shoot this turn. Only defenders can block.

Each defender may also choose defensive foci for free, including **Mark**, **Box Out**, and any focus granted by a skill. With x active foci, apply −(x − 1) to every contest associated with any of those foci.

#### 4.3.1. Shooting and blocking

Resolve a declared shot after the defensive phase. The shooter makes a shooting check. Success means a basket and failure means a miss, subject to blocks.

- Difficulty is 5 within 3 feet of the basket. Beyond that, add about 0.6 per additional foot and round up. A 15-foot shot has difficulty 13 and a three-pointer just beyond the arc has difficulty 17. Free throws have fixed difficulty 10.
- Add 20 difficulty if the shooter is between the basket and the baseline and the backboard obstructs the shot.
- Apply −2 to the check if the shooter has a speed marker, and −1 for each defender guarding the shooter within 8 feet.

A field-goal check that falls short of the difficulty by **14 or more** is an airball. The defense gains possession immediately, even if a defender committed a shooting foul. Skip free throws and the rebound. An ordinary miss still allows a rebound unless a foul leads to free throws.

The defender must be within **8 feet** of their assigned opponent to declare a block and within 8 feet of the assigned shooter at resolution. Each eligible blocker contests Reach vs. the shooter's Reach. Apply no distance penalty within 3 feet, −1 beyond 3 through 6 feet, and −2 beyond 6 through 8 feet.

| Defender's result | Effect |
| --- | --- |
| Critical success | Block the shot and gain possession. |
| Ordinary success | Force a miss. |
| Ordinary failure | Leave the shot result unchanged. |
| Critical failure | Leave the result unchanged and commit a shooting foul. Only the first critical failure counts as a foul. |

The shooter spends 1 stamina and 2 AP. Each blocker spends 1 stamina and 1 AP.

#### 4.3.2. Dribbling and on-ball defense

During the offensive phase, when a dribbler passes near an assigned defender using **Mark**, the defender contests Lateral Quickness vs. the dribbler's Ball Handling. A critical success steals the ball. An ordinary success stops the dribbler and removes any speed marker. On failure the dribbler continues.

#### 4.3.3. Passing and interception

Resolve a declared pass after the defensive phase. Each defender in the passing lane contests Lateral Quickness vs. the passer's Ball Handling. A defender less than 5 feet from the passer takes −2.

- Critical success steals the ball.
- Ordinary success deflects the pass and gives the receiver 1 imbalance per successful defender.
- Failure leaves the pass unchanged.

Passing costs 1 AP and no stamina. A player with a pending pass cannot change its target or submit another pass, including a special pass, until the turn resolves.

#### 4.3.4. Fighting for position and boxing out

During the offensive phase, resolve this contest when a player moves past a defender using **Box Out**. During the defensive phase, resolve it when a player moves past a screener. The player holding position contests Strength vs. the mover's Strength. On success the mover cannot move for the rest of the turn and loses any speed marker. On failure movement continues unaffected.

The mover spends 2 stamina and the player holding position spends 1.

#### 4.3.5. Rebounding

Resolve a rebound **immediately** after a live miss or a missed final free throw. Airballs and critical blocks end the possession without a rebound. All players near the basket contest rebounding. The highest total wins the ball. Apply −1 for each player between the contestant and the landing spot, and −1 per 3 feet from the basket. Each participant spends 1 stamina.

#### 4.3.6. Off-ball defense

During the offensive phase, when an off-ball player passes near an assigned defender using **Mark**, the defender contests Lateral Quickness vs. the mover's Speed. Success stops the mover and removes any speed marker. On failure the mover continues.

## 5. Sample player cards

| Player | Shooting | Reach | Lateral Quickness | Strength | Ball Handling | Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stephen Curry | 5 | 0 | 2 | 1 | 4 | 3 |
| Klay Thompson | 5 | 1 | 4 | 4 | 1 | 2 |
| Draymond Green | 2 | 3 | 5 | 5 | 3 | 2 |
| Kevin Durant | 4 | 4 | 3 | 3 | 4 | 3 |
| Andre Iguodala | 2 | 3 | 5 | 3 | 2 | 2 |
| LeBron James | 3 | 5 | 3 | 5 | 4 | 4 |
| Kyrie Irving | 5 | 0 | 3 | 1 | 5 | 3 |
| Kevin Love | 4 | 4 | 2 | 4 | 2 | 2 |
| JR Smith | 4 | 2 | 4 | 1 | 3 | 2 |
| Tristan Thompson | 0 | 4 | 3 | 4 | 0 | 3 |

### 5.1. Stephen Curry

**Shooter**

- **Quick Release (passive).** Shooting costs 1 fewer AP.
- **Three-Point Master (passive).** Gain +2 Shooting beyond the arc.
- **Gravity.** Spend 1 stamina and 1 AP. Choose a nearby defender and contest Shooting vs. Lateral Quickness. If you win, the defender switches to guarding you.

**Isolation scorer**

- **Ankle Breaker.** Spend 3 stamina and 3 AP. Contest Ball Handling vs. Lateral Quickness separately against every defender guarding you. Add your Shooting rating to Ball Handling for these contests. Give each defender 1–3 imbalance on an ordinary success or 5 on a critical success.
- **Mismatch (once per turn).** Choose a defender guarding you and contest Ball Handling vs. Lateral Quickness. On success that defender loses 1 Lateral Quickness for one turn.

**Playmaker**

- **Flair Pass.** Gain +2 against interceptions. Also make a Ball Handling check with difficulty equal to **half the pass distance in feet, rounded up**. On failure the ball goes out of bounds and possession changes.
- **Pocket Pass.** Spend 1 AP and 1 stamina to pass with +1 Ball Handling against interceptions. If you pass from outside the arc to a teammate inside it, the receiver gains +1 Shooting next turn after the catch.

### 5.2. Klay Thompson

**Shooter**

- **Catch and Shoot (passive).** After catching a pass and before dribbling, shooting costs 1 fewer AP.
- **Three-Point Elite (passive).** Gain +1 Shooting beyond the arc.
- **Step-Back Jumper.** Spend 3 AP and 3 stamina. Move 3 feet in any backward direction and shoot. If a defender guarding you is nearby, contest Strength vs. Strength. On success give that defender 3 imbalance.
- **Pump Fake (Gather).** Spend 1 AP and contest Shooting vs. your defender's Reach. On success give the defender 1–3 imbalance.

**Point-of-attack defender**

- **Entangle.** On defense only, spend 2 stamina. Until possession changes, acceleration, direction changes, and stops each cost 1 fewer AP.

### 5.3. Draymond Green

**Versatile defender**

- **Help Defense (focus).** When the ball handler passes nearby, contest Lateral Quickness vs. Ball Handling even if you guard someone else. A critical success steals the ball. An ordinary success stops the handler and removes any speed marker. Failure leaves movement unchanged.
- **Gamble for a Steal (focus).** When a pass travels nearby, contest Lateral Quickness vs. the passer's Ball Handling. A critical success steals the ball. An ordinary success deflects it out of bounds. On failure you gain 3 imbalance.
- **Defensive Captain.** Spend 2 AP. All teammates pay 1 fewer AP to switch assignments this turn.
- **Defensive IQ (passive).** Switching assignments costs 1 fewer AP.

**Rim protector**

- **Block Master (passive).** Gain +2 Reach when attempting a block.

**Screener**

- **Hard Screen (passive).** Give an opponent 1–3 imbalance when your screen stops them.

### 5.4. Kevin Durant

**Shooter**

- **High Release (passive).** Gain +2 Reach against attempts to block your shot.
- **Three-Point Elite (passive).** Gain +1 Shooting beyond the arc.
- **Midrange Master (passive).** Gain +2 Shooting from 10 feet out to the three-point line.

**Isolation scorer**

- **Crossover.** Spend 1 stamina and 1 AP to change direction. Contest Speed vs. Lateral Quickness against each defender guarding you. On success give that defender a speed marker pointing in your direction **before** the change.
- **Pull-Up Jumper.** Spend 2 stamina and 2 AP, remove your speed marker, and shoot.

### 5.5. Andre Iguodala

**Slasher**

- **Elite Finisher (passive).** Gain +1 Shooting within 5 feet of the basket.

**Shooter**

- **Rhythm Shot.** Spend 2 AP and 1 stamina to gain +1 on the shot roll. You may use this skill repeatedly in one turn. All bonuses stack and expire together at the end of the turn, even if you never shoot.

**Versatile defender**

- **Help Defense (focus).** When the ball handler passes nearby, contest Lateral Quickness vs. Ball Handling even if you guard someone else. A critical success steals the ball. An ordinary success stops the handler and removes any speed marker. Failure leaves movement unchanged.
- **Defensive IQ (passive).** Switching assignments costs 1 fewer AP.

**Point-of-attack defender**

- **Quick Hands.** If you guard the nearby ball handler, spend 1 AP and contest Lateral Quickness vs. Ball Handling. A critical success steals the ball. A critical failure commits a foul. Other results have no effect.
- **Entangle.** On defense only, spend 2 stamina. Until possession changes, acceleration, direction changes, and stops each cost 1 fewer AP.
- **Physical Defense (passive).** An ordinary success when marking the ball handler gives them 1 imbalance.

### 5.6. LeBron James

**Slasher**

- **Master Finisher (passive).** Gain +2 Shooting within 5 feet of the basket.
- **Drive and Kick (passive).** Gain +1 Ball Handling when passing within 10 feet of the basket.
- **Contact Finish (passive).** Within 5 feet of the basket, if you have a speed marker, add your Strength to Reach against blocks.
- **Bulldoze.** While handling the ball, spend 3 AP and 2 stamina. Gain a speed marker and move 10 feet in any direction. Take −2 Ball Handling during this move. In marking contests also add your Strength to Ball Handling.

**Playmaker**

- **Lob Pass.** Spend 3 AP to pass. Players more than 5 feet from the intended receiver take −3 Lateral Quickness on interception contests.
- **Pocket Pass.** Spend 1 AP and 1 stamina to pass with +1 Ball Handling against interceptions. If you pass from outside the arc to a teammate inside it, the receiver gains +1 Shooting next turn after the catch.

**Finisher**

- **Cut.** Spend 3 AP and 2 stamina to move 10 feet in any direction with +2 Speed during the move.

**Post player**

- **Enter Post Mode.** Spend 2 AP. Gain +2 Ball Handling and lose the ability to gain speed markers while in this mode. Passing or shooting ends the mode.
- **Back Down (requires post mode).** Exactly one defender must be guarding you. Choose a forward direction. Both paths must be clear of other players. Spend 3 AP and 2 stamina. The defender gains 3 imbalance and loses 2 stamina. Contest Strength vs. Strength. On success both players move 3 feet in the chosen direction. On failure neither moves.
- **Post Fadeaway (requires post mode).** Spend 3 AP and 2 stamina. Move 3 feet in any backward direction and shoot with +2 Reach against blocks and −1 Shooting on the shot check. Exit post mode.
- **Post Spin (requires post mode).** Spend 1 AP and 1 stamina, gain a speed marker, and move 5 feet in any forward direction. Exit post mode.

### 5.7. Kyrie Irving

**Isolation scorer**

- **Ankle Breaker.** Spend 3 stamina and 3 AP. Contest Ball Handling vs. Lateral Quickness separately against every defender guarding you. Add your Shooting rating to Ball Handling for these contests. Give each defender 1–3 imbalance on an ordinary success or 5 on a critical success.
- **Tough Shot.** Spend 3 AP and 2 stamina to shoot with +2 Reach against blocks and −1 Shooting on the shot check.
- **Acrobatic Shooting (passive).** Ignore the shooting penalty from your speed marker.
- **Crossover.** Spend 1 stamina and 1 AP to change direction. Contest Speed vs. Lateral Quickness against each defender guarding you. On success give that defender a speed marker pointing in your direction **before** the change.

### 5.8. Kevin Love

**Post player**

- **Seal Off.** Spend 2 stamina to add your Strength to Speed this turn.
- **Enter Post Mode.** Spend 2 AP. Gain +2 Ball Handling and lose the ability to gain speed markers while in this mode. Passing or shooting ends the mode.
- **Back Down (requires post mode).** Exactly one defender must be guarding you. Choose a forward direction. Both paths must be clear of other players. Spend 3 AP and 2 stamina. The defender gains 3 imbalance and loses 2 stamina. Contest Strength vs. Strength. On success both players move 3 feet in the chosen direction. On failure neither moves.
- **Post Fadeaway (requires post mode).** Spend 3 AP and 2 stamina. Move 3 feet in any backward direction and shoot with +2 Reach against blocks and −1 Shooting on the shot check. Exit post mode.
- **Post Finish (requires post mode).** Only within 5 feet of the basket, spend 2 AP and 1 stamina to shoot with +2 Reach against blocks and −1 Shooting on the shot check. Exit post mode.
- **Post Spin (requires post mode).** Spend 1 AP and 1 stamina, gain a speed marker, and move 5 feet in any forward direction. Exit post mode.

**Playmaker**

- **Lob Pass.** Spend 3 AP to pass. Players more than 5 feet from the intended receiver take −3 Lateral Quickness on interception contests.
- **Quarterback Pass (passive).** Gain +2 Ball Handling on passes longer than 25 feet.

**Shooter**

- **Three-Point Elite (passive).** Gain +1 Shooting beyond the arc.
- **Pump Fake (Gather).** Spend 1 AP and contest Shooting vs. your defender's Reach. On success give the defender 1–3 imbalance.

**Rebounder**

- **Elite Defensive Rebounder (passive).** Gain +1 Reach when contesting a defensive rebound.

### 5.9. JR Smith

**Isolation scorer**

- **Hot Streak (passive).** Each made shot adds +1 to the next shooting check, stacking up to +3. A miss clears all stacks.
- **Clutch Shooter (passive).** Gain +1 on the shooting check if at least one defender is within 3 feet.
- **Pull-Up Jumper.** Spend 2 stamina and 2 AP, remove your speed marker, and shoot.
- **Tough Shot.** Spend 3 AP and 2 stamina to shoot with +2 Reach against blocks and −1 Shooting on the shot check.

**Point-of-attack defender**

- **Entangle.** On defense only, spend 2 stamina. Until possession changes, acceleration, direction changes, and stops each cost 1 fewer AP.

### 5.10. Tristan Thompson

**Rebounder**

- **Offensive Rebound Master (passive).** Gain +2 Reach when contesting an offensive rebound.
- **Crash the Boards.** Once per player per turn, after a teammate declares a shot, spend 1 stamina to move up to 5 feet and gain a speed marker. The skill refreshes after the defensive phase resolves.
- **Elite Box Out (passive).** With the Box Out focus active, gain +1 Strength in contests for position.

**Pick-and-roll finisher**

- **Roll to the Rim.** While setting a screen, spend 1 stamina to move up to 5 feet toward the basket and gain a speed marker.
- **Hard Screen (passive).** Give an opponent 1–3 imbalance when your screen stops them.

**Inside finisher**

- **Easy Finish (passive).** After catching a pass within 5 feet of the basket, gain +3 Shooting until you dribble.
