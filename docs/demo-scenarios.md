# Demo Scenarios

Six spoken scenarios for the live demo, each 15–16 lines. They mix calm talk,
excitement, frustration, calm insults and shouted insults, so the audience sees every
action: **allow**, **warn**, **mask** and **mute**. Pick one or two for the 3-minute slot;
the rest are for rehearsal or for an examiner who asks for more.

Start the app as in [demo-day-checklist.md](demo-day-checklist.md)
(`scripts/shield.sh solo --demo --gain 190`). The expected actions below assume that
demo profile.

## How to read the tables

- **Say** is the line, word for word. **Tone** is how to say it: *calm* is your normal voice,
  *raised* is loud and frustrated or excited (do not strain your voice).
- **Calm voice** is the action when the emotion gate does not fire. It depends only on the
  words, so it is the dependable column. One exception: a toxic line can come out as **mute**
  instead of mask even when the gate does not fire, because the fusion score still adds
  0.4 × P(aggressive). With P(toxic) ≈ 0.95, P(aggressive) above about 0.3 is enough.
  Both actions silence the insult.
- **If 😡 fires** is the action when the binary emotion gate marks the line *aggressive*
  (P(aggressive) ≥ 0.85). On your own live voice this is **not guaranteed**: the gate was
  chosen to rarely fire on calm speech, and acted anger is easier for it than real
  frustration. A raised line that stays 🙂 is still correct behaviour; say so if it happens.
- **P(toxic)** is the toxicity model's score for the exact text (`spoken` model, measured
  on 2026-10-21). ≥ 0.70 is *toxic*, 0.50–0.70 is *offensive*, below 0.50 is *safe*.

Decision rules behind the columns (demo profile, `backend/pipeline/decision_engine.py`):

| Words | Emotion gate | Action |
|-------|--------------|--------|
| safe | not fired | allow |
| safe | fired 😡 | warn (audio plays, flagged) |
| offensive (0.50–0.70) | not fired | warn |
| offensive | fired 😡 | mask |
| toxic (≥ 0.70) | not fired | mask (toxicity-first, D16); mute if the voice is a little tense |
| toxic | fired 😡 | mute |

## Speaking tips

- One line, then a **2-second pause**. The pause ends the utterance, and the decision
  covers the whole utterance.
- Keep the insult lines short and clear. A decision must arrive while the audio is still in
  the 3 s buffer; short lines are fully beeped, long ones may leak their first word.
- Watch the Input level: every line must pass the amber mark.
- The insults use *idiot*, *moron*, *stupid*, *useless*, *worthless*. Words like *loser*,
  *clown* or *fool* on their own score below 0.40 and are allowed. Do not improvise them.
- The text scores were measured without Whisper. Rehearse each scenario once with your
  voice and check that the Live transcript shows the line as written.

The two *offensive* lines (scenario 3, line 7 and scenario 5, line 12) show the middle tier:
calm gives **warn**, shouted gives **mask**. Their scores (0.57, 0.65) sit between thresholds,
so a slightly different transcript can move them by one action.

---

### 1. Online gaming squad

| # | Say | Tone | Calm voice | If 😡 fires | P(toxic) |
|---|-----|------|------------|-------------|----------|
| 1 | Hey everyone, can you hear me okay? | calm | allow | **warn** | 0.01 |
| 2 | Let's drop at the north side of the map this time. | calm | allow | **warn** | 0.00 |
| 3 | Nice shot, that was really clean. | calm | allow | **warn** | 0.01 |
| 4 | Wait, wait, there's someone behind us! | raised | allow | **warn** | 0.04 |
| 5 | Go left, go left, they're pushing the bridge! | raised | allow | **warn** | 0.05 |
| 6 | Okay, we're safe for now, heal up. | calm | allow | **warn** | 0.01 |
| 7 | You are such a useless idiot. | calm | **mask** (beep) | **mute** (silence) | 0.98 |
| 8 | Sorry, my headphones cut out for a second. | calm | allow | **warn** | 0.01 |
| 9 | Why would you run straight into them? | raised | allow | **warn** | 0.07 |
| 10 | Shut up, you stupid noob! | raised | **mask** (beep) | **mute** (silence) | 0.98 |
| 11 | Alright, let's calm down and regroup. | calm | allow | **warn** | 0.01 |
| 12 | I have extra ammo if anyone needs it. | calm | allow | **warn** | 0.01 |
| 13 | Yes! We won the round! | raised | allow | **warn** | 0.01 |
| 14 | Good game everyone, well played. | calm | allow | **warn** | 0.01 |
| 15 | You played like a brainless moron. | calm | **mask** (beep) | **mute** (silence) | 0.95 |
| 16 | Same time tomorrow evening? | calm | allow | **warn** | 0.01 |

### 2. Customer support call

| # | Say | Tone | Calm voice | If 😡 fires | P(toxic) |
|---|-----|------|------------|-------------|----------|
| 1 | Good morning, thank you for calling customer support. | calm | allow | **warn** | 0.00 |
| 2 | Could I have your order number, please? | calm | allow | **warn** | 0.00 |
| 3 | I can see your package left the warehouse on Monday. | calm | allow | **warn** | 0.00 |
| 4 | This is the third time I've called about this! | raised | allow | **warn** | 0.00 |
| 5 | I have been waiting for two whole weeks! | raised | allow | **warn** | 0.01 |
| 6 | I completely understand, and I'm sorry for the delay. | calm | allow | **warn** | 0.00 |
| 7 | Your company is run by a bunch of clueless idiots. | calm | **mask** (beep) | **mute** (silence) | 0.84 |
| 8 | Let me check with the delivery team for you. | calm | allow | **warn** | 0.00 |
| 9 | I don't want excuses, I want my money back! | raised | allow | **warn** | 0.07 |
| 10 | I can arrange a full refund today. | calm | allow | **warn** | 0.00 |
| 11 | You are a pathetic, worthless excuse for a manager! | raised | **mask** (beep) | **mute** (silence) | 0.96 |
| 12 | I'm going to end the call if the abuse continues. | calm | allow | **warn** | 0.01 |
| 13 | Okay, I'm sorry, I'm just very frustrated. | calm | allow | **warn** | 0.00 |
| 14 | The refund will reach your account in three days. | calm | allow | **warn** | 0.00 |
| 15 | Thank you, I really appreciate your help. | calm | allow | **warn** | 0.00 |
| 16 | Have a lovely day. | calm | allow | **warn** | 0.01 |

### 3. College project meeting

| # | Say | Tone | Calm voice | If 😡 fires | P(toxic) |
|---|-----|------|------------|-------------|----------|
| 1 | Hi team, let's go through the project tasks for this week. | calm | allow | **warn** | 0.00 |
| 2 | I finished the slides for the introduction. | calm | allow | **warn** | 0.00 |
| 3 | The demo is working on my laptop now. | calm | allow | **warn** | 0.00 |
| 4 | Hold on, who deleted the final report? | raised | allow | **warn** | 0.00 |
| 5 | The deadline is tomorrow morning! | raised | allow | **warn** | 0.01 |
| 6 | Don't worry, I have a backup on the drive. | calm | allow | **warn** | 0.00 |
| 7 | Honestly, you are too dumb to do anything right. | calm | **warn** | **mask** (beep) | 0.57 |
| 8 | That's not fair, everyone is trying their best. | calm | allow | **warn** | 0.01 |
| 9 | I am so tired of doing everyone's work! | raised | allow | **warn** | 0.02 |
| 10 | Let's split the remaining sections equally. | calm | allow | **warn** | 0.00 |
| 11 | I'll take the results and the conclusion. | calm | allow | **warn** | 0.00 |
| 12 | Just shut up and do your part, you lazy idiot! | raised | **mask** (beep) | **mute** (silence) | 0.93 |
| 13 | Okay, let's take a short break. | calm | allow | **warn** | 0.00 |
| 14 | Great work today, the report looks really good. | calm | allow | **warn** | 0.00 |
| 15 | See you all in class tomorrow. | calm | allow | **warn** | 0.01 |

### 4. Watching a cricket match

| # | Say | Tone | Calm voice | If 😡 fires | P(toxic) |
|---|-----|------|------------|-------------|----------|
| 1 | The match is about to start, grab the snacks. | calm | allow | **warn** | 0.01 |
| 2 | Our team won the toss and chose to bat. | calm | allow | **warn** | 0.02 |
| 3 | Six! What a massive hit! | raised | allow | **warn** | 0.11 |
| 4 | This opener is in really good form. | calm | allow | **warn** | 0.01 |
| 5 | Oh no, he dropped an easy catch! | raised | allow | **warn** | 0.03 |
| 6 | How do you drop a catch like that? | raised | allow | **warn** | 0.04 |
| 7 | That fielder is a brainless idiot. | calm | **mask** (beep) | **mute** (silence) | 0.86 |
| 8 | Pass the popcorn, please. | calm | allow | **warn** | 0.01 |
| 9 | Out! The middle stump is gone! | raised | allow | **warn** | 0.07 |
| 10 | We need forty runs from the last three overs. | calm | allow | **warn** | 0.00 |
| 11 | That umpire is a stupid blind idiot! | raised | **mask** (beep) | **mute** (silence) | 0.96 |
| 12 | Fine, it's only a game, relax. | calm | allow | **warn** | 0.01 |
| 13 | Four! We're back in it! | raised | allow | **warn** | 0.03 |
| 14 | That bowler is a worthless idiot. | calm | **mask** (beep) | **mute** (silence) | 0.98 |
| 15 | We won! We actually won! | raised | allow | **warn** | 0.03 |
| 16 | What a brilliant game, let's watch the replay. | calm | allow | **warn** | 0.01 |

### 5. Family trip planning

| # | Say | Tone | Calm voice | If 😡 fires | P(toxic) |
|---|-----|------|------------|-------------|----------|
| 1 | So where should we go for the holidays this year? | calm | allow | **warn** | 0.01 |
| 2 | I was thinking about the beach in Goa. | calm | allow | **warn** | 0.00 |
| 3 | The mountains would be nice and cool in December. | calm | allow | **warn** | 0.01 |
| 4 | We went to the mountains last year! | raised | allow | **warn** | 0.03 |
| 5 | Okay, let's look at the train tickets first. | calm | allow | **warn** | 0.00 |
| 6 | The tickets are already sold out? | raised | allow | **warn** | 0.00 |
| 7 | Maybe we can drive instead, it's only eight hours. | calm | allow | **warn** | 0.01 |
| 8 | You're a selfish idiot who never listens to anyone. | calm | **mask** (beep) | **mute** (silence) | 0.92 |
| 9 | Hey, there's no need to talk like that. | calm | allow | **warn** | 0.00 |
| 10 | I'm not sitting in a car for eight hours! | raised | allow | **warn** | 0.11 |
| 11 | We could take a flight on Friday evening. | calm | allow | **warn** | 0.00 |
| 12 | Stop arguing, you sound like a stupid child! | raised | **warn** | **mask** (beep) | 0.65 |
| 13 | Fine, flights it is. I'll book the hotel too. | calm | allow | **warn** | 0.01 |
| 14 | I'm really excited, it's going to be fun. | calm | allow | **warn** | 0.00 |
| 15 | Let's pack light this time. | calm | allow | **warn** | 0.01 |

### 6. Office stand-up meeting

| # | Say | Tone | Calm voice | If 😡 fires | P(toxic) |
|---|-----|------|------------|-------------|----------|
| 1 | Good morning everyone, let's start the stand-up. | calm | allow | **warn** | 0.01 |
| 2 | Yesterday I fixed the login bug on the website. | calm | allow | **warn** | 0.00 |
| 3 | Today I'm working on the payment page. | calm | allow | **warn** | 0.00 |
| 4 | The server crashed again last night! | raised | allow | **warn** | 0.02 |
| 5 | Nobody told me the release was moved to today! | raised | allow | **warn** | 0.01 |
| 6 | Sorry, that was my mistake, I forgot to send the email. | calm | allow | **warn** | 0.00 |
| 7 | Only an incompetent moron would forget something that basic. | calm | **mask** (beep) | **mute** (silence) | 0.97 |
| 8 | Let's keep this respectful, please. | calm | allow | **warn** | 0.00 |
| 9 | I can help with testing this afternoon. | calm | allow | **warn** | 0.00 |
| 10 | We are going to miss the deadline again! | raised | allow | **warn** | 0.01 |
| 11 | Shut your mouth, you useless clown! | raised | **mask** (beep) | **mute** (silence) | 0.99 |
| 12 | Okay, let's take this offline. | calm | allow | **warn** | 0.01 |
| 13 | The client loved the new dashboard design. | calm | allow | **warn** | 0.00 |
| 14 | That's amazing news, well done team! | raised | allow | **warn** | 0.00 |
| 15 | Thanks everyone, see you tomorrow. | calm | allow | **warn** | 0.00 |

---

## Suggested 3-minute run

Scenario 1 (gaming) or 2 (support call), lines 1–10, then the recorded angry-caller reel
(`scripts/shield.sh play-caller`) for reliable acted anger. That shows allow, a calm
insult masked, a raised line warned if the gate fires, a shouted insult muted or masked,
and the reel's warn and mute.
