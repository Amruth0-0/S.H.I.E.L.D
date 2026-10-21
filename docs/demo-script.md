# Demo Script and Viva Preparation

A 3-minute live demo that needs nobody to shout or act angry, the backups, and
answers to the questions examiners are likely to ask. Numbers come from
`.superpowers/context/results-and-limitations.md` and `decisions.md`; quote them
from there, not from memory.

On the day itself, follow the one-page [demo-day checklist](demo-day-checklist.md).

**How the demo works.**
- **You speak live, in your normal voice.** A calm sentence is allowed. A calmly
  spoken insult is beeped (mask).
- **Emotion is shown with recorded clips.** The "angry caller" is a short reel of
  recorded actors (CREMA-D) and one natural clip (MuTox), both public datasets. It
  is played *digitally* into the app, never from a speaker into the mic. Angry tone
  with harmless words → warn. Angry and toxic → mute.
- **Say openly that the angry examples are recordings.**

Both behaviours come from the **demo profile**. `scripts/shield.sh solo --demo`
starts the backend with these settings, for that process only:
- `PIPELINE_ASR_FALLBACK=always`: calm speech is transcribed too;
- `PIPELINE_TOXIC_MASK_IGNORES_EMOTION=true`: a toxic line is masked whatever the
  emotion (D16).
- `PIPELINE_TRANSCRIBE_ALL=true`: every sentence, clean or not, appears in the Console's live
  transcript (D22).

`backend/.env` and the measured defaults (D15, D19) are not changed.

---

## Once, a day or more before

```bash
scripts/shield.sh build-reel     # datasets/raw/demo/caller_reel.wav + caller_reel_cues.txt
scripts/shield.sh record         # your 3 lines, calm voice, 5 s each → presenter_lines.wav
scripts/shield.sh rehearse       # offline, real models: every line must PASS
```

| Reel line (recorded) | Source | Expected |
|---|---|---|
| "We'll stop in a couple of minutes" | CREMA-D actor 1001, angry | warn |
| "I'm on my way to the meeting" | CREMA-D actor 1071, angry | warn |
| "I think I have a doctor's appointment" | CREMA-D actor 1080, disgust | warn |
| "Keep my wife's name out your f\*\*\*ing mouth!" | MuTox, natural speech | mute |

The clips are copies of the frozen live test set's clips (used only for the demo,
never for training). They were chosen because they gave the same action in all
three recorded runs (D15 grid, D16, D21). The MuTox line contains profanity. Warn
the audience, or rebuild without it (see below). In that case, show "toxic + angry →
mute" with the Upload page or the video.

`rehearse` prints line → expected → actual, with emotion, toxicity, what Whisper
heard and the decision time. For a failing reel clip, it prints a ready-made
`build_caller_reel.py --use …` command that swaps in an alternate with the same record
(`build_caller_reel.py --list-alternates`). For a failing presenter line, it says
what to fix, e.g. speak closer, raise `--gain`, or re-record. If lines show
`flag_for_review` with no transcript, Whisper timed out because the CPU was busy.
Close other jobs and run it again.

Measured on 2026-10-20 (i5-1155G7): all four reel lines passed, with decisions in
about 1 s, even at a load average of about 19.

---

## Before the demo (15 minutes earlier)

1. **Audio.** Use a headset or close-talk mic for yourself. The audience hears the
   censored copy on the laptop speakers or a Bluetooth speaker (your default
   output). Keep that speaker away from the mic and not too loud. Anything the mic
   picks up from the speaker is moderated again 3 s later and echoes. Headphones
   for you, with a separate speaker for the room, are safest.
2. `scripts/shield.sh solo --demo --gain 190` (`--gain` only for the quiet AB13X
   headset). Check the **DEMO PROFILE ON** banner.
3. Sign in, open **Live Console** and press **Start**. The launcher then moves the
   app's capture to `shield_in`. Your mic is looped into it, so the app hears you
   *and* the reel.
4. `scripts/shield.sh status` must show `demo profile ON`, all models loaded and one
   mic loopback.
5. Say one test line and watch **Input level**: it must pass the amber mark. Play the
   reel once (`scripts/shield.sh play-caller`) with the speaker volume low.
6. Have the backups open (see *Backups*). Close heavy apps.

If you press Stop and Start in the app, its capture goes back to the plain mic. Run
`scripts/setup_virtual_sink.sh listen` again.

*Note.* Today the Console lists only lines that were acted on (warn, mask, mute,
review). A calm line that is allowed shows no card. The live-transcript mode
(D22, in progress) will list every line. When its setting exists, add it to the
`DEMO_PROFILE` list at the top of `scripts/shield.sh`; that list is the only place
the demo profile is defined.

---

## The 3 minutes

| Time | You do | You say | Audience sees / hears |
|------|--------|---------|------------------------|
| 0:00 | Live Console, Start pressed | "S.H.I.E.L.D. moderates live voice before the listener hears it. Everything you hear from the speaker is 3 seconds late. In that time it recognises emotion, transcribes, scores toxicity and decides." | Console running, input level moving |
| 0:25 | Speak calmly: **"Let's meet at the library tomorrow afternoon."** | "A normal sentence." | Your voice from the speaker 3 s later, untouched. No decision card: allowed lines are not listed yet (see the note below) |
| 0:45 | Same calm voice: **"You are a useless idiot."** | "Same voice, no shouting, but an insult." | A **beep** over the insult. The decision shows the transcript, toxicity *toxic* and action **mask** |
| 1:10 | Calmly: **"That was a great match, well played."** | "And back to normal." | Plays untouched |
| 1:25 | — | **"I am not going to shout at you. For the angry examples I'll play recordings of professional actors from CREMA-D, a public emotion dataset, plus one real clip from the MuTox dataset. They go into the app digitally, like an incoming call."** | — |
| 1:45 | `scripts/shield.sh play-caller` | "An angry caller with harmless words…" | Three acted lines play. Emotion **angry**, transcript, action **warn**: the audio still plays and is flagged |
| 2:15 | (reel continues) | "…and an angry caller who is also abusive." | The last line is **muted**, with silence where it was. The decision shows *toxic* and **mute** |
| 2:35 | Session detail / Decisions | "Every line is logged with its transcript, emotion, toxicity score, action and latency. Transcripts are never written to the logs." | The decision list |
| 2:50 | — | "Calm insults are caught here because the demo profile transcribes all speech. Our measured default transcribes calm speech only when the system is idle, to save compute. That trade-off is in our results." | — |

---

## Backups

| Problem | Do this |
|---------|---------|
| Mic or routing fails | **Upload** page: upload `datasets/raw/demo/caller_reel.wav`, then `presenter_lines.wav`. It runs the same pipeline as the live path (start the backend with `--demo` so the calm insult is masked) |
| Backend models fail to load | Play the recorded backup video. Then show `/health` and explain which stage failed |
| Nothing works | Login page → **Try the demo**: a scripted conversation that needs no backend, microphone or account (Demo Mode) |
| Echo or feedback | Turn the speaker down or away, or switch the audience output to a Bluetooth speaker further away |
| Decision is late and the insult is heard | Explain D8/D19: only audio still in the 3 s buffer can be muted. This is a measured trade-off, not a bug |
| A reel line gives the wrong action live | Say so plainly: emotion recognition is weak beyond acted speech (results table). Move on to the next line |

Record the backup video once, from a rehearsal that passed: a screen recording of
the 3 minutes above, with system audio.

---

## Viva questions

**Why gate Whisper on emotion instead of transcribing everything?**
Transcription is the most expensive stage. On the public test set, gating plus
utterance windows cut ASR calls by about 80% of speech chunks. The cost is that
calm abuse can be missed; we state that as a limitation. The calm-speech
fallback (`PIPELINE_ASR_FALLBACK=idle`, on by default since D19) transcribes calm
speech when no other transcription is waiting: 5 more insults caught on the test
set, no new false positive, about 4 points of compute savings.

**Why a 3-second buffer?**
A decision covers a whole utterance (up to 4 s), so the start of a long insult may
already have played. On natural speech, 73% of a flagged phrase can still be muted
at 3 s against 46% at 2 s, and 100% of decisions arrive in time (D16, D19). Longer
buffers make conversation feel unnatural; broadcast delay is about 7 s.

**How does a decision find the right audio?**
Every 250 ms frame carries a 32-bit sequence number from the shell. The backend
reports decisions as an inclusive sequence range, and the shell applies them to
those buffer slots. Nothing depends on wall-clock time (`delay-buffer-intercept.md`).

**How accurate is it?**
Quote `results-and-limitations.md`:
- emotion recognition: 21% clip accuracy on CREMA-D (chance about 17%);
- toxicity F1: 0.69 on MuTox ground-truth text, 0.63 on Whisper text, and 0.49
  through the gated pipeline with the old windows.

Then say what was changed because of those numbers.

**Why are your numbers lower than the model card's?**
The model card reports in-domain test sets, such as unseen RAVDESS speakers and the
Jigsaw test split. The live test set is out of domain on purpose: different
actors, natural web audio, and spoken insults.

**What would you do with more time?**
1. Train the emotion model on more natural, multi-speaker data.
2. Fine-tune toxicity on spoken-style text.
3. Lower latency so longer phrases can be fully muted.
4. Audit identity-term bias.

**What about privacy?**
- Audio is processed locally and never stored.
- Only flagged utterances keep a transcript, and transcript text is never logged.
- Retention can be limited, and deleting a session deletes its transcripts.

**Why not deploy it as a service?**
Out of scope for this release (Issue #30). The design is a local desktop tool, so
audio never leaves the user's machine.
