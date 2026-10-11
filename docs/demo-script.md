# Demo Script and Viva Preparation

A 5-minute live demo, a fallback plan, and answers to the questions examiners are
likely to ask. Numbers come from `.superpowers/context/results-and-limitations.md`
and `decisions.md`; quote them from there, not from memory.

---

## Before the demo (15 minutes earlier)

1. Start the backend and open `http://127.0.0.1:8000/health`. Check `"ready": true`
   and that no stage says mock.
2. Start the desktop app, sign in, and check that the delay is 2 s.
3. **Linux:** run `scripts/setup_virtual_sink.sh up` and `speak`. Join a test call
   on a second device that has `SHIELD_mic` as its microphone.
4. Do one dry run of each line below.
5. Have the backup video and an upload file ready (see *Fallback*).

---

## The 5 minutes

| Time | Show | Say |
|------|------|-----|
| 0:00 | Home page | "S.H.I.E.L.D. moderates live voice before the listener hears it. It holds audio for 2 seconds, decides, and beeps or silences harmful speech." |
| 0:30 | Architecture diagram (`architecture.md`) | "Rust shell captures audio, FastAPI backend runs emotion recognition, Whisper and a toxicity classifier, and the decision comes back to the shell's buffer by sequence number." |
| 1:15 | Live Console; speak calmly | "Calm speech: emotion recognition does not trigger, Whisper never runs. That gating is where about 80% of the transcription compute is saved." |
| 2:00 | Say a scripted line angrily, no insult | "Aggressive tone, harmless words: warn. The audio still plays." |
| 2:45 | Say a scripted angry insult | "Aggressive and toxic: mute. The listener on the call hears silence where the insult was." |
| 3:30 | Session detail page | "Every decision is stored with its transcript, scores and latency. Transcripts never go to the logs and can be auto-expired." |
| 4:15 | Results table | "On public corpora we measured where it fails: calm insults pass by design, emotion recognition does not generalise beyond acted speech, and toxicity on natural speech reaches F1 0.69. These are the next steps." |

Scripted lines (no real names):

- **Clean, angry:** "I told you three times already, stop moving my things!"
- **Toxic, angry:** "Shut up, you useless idiot!"

---

## Fallback

| Problem | Do this |
|---------|---------|
| Microphone or routing fails | Upload page: analyse a prepared WAV with the same lines; it runs the identical pipeline |
| Backend models fail to load | Play the backup video; then show `/health` and explain the stage that failed |
| Decision is late, insult is heard | Explain D8: only audio still in the 2 s buffer can be muted. This is a measured trade-off, not a bug. |

---

## Viva questions

**Why gate Whisper on emotion instead of transcribing everything?**
Transcription is the most expensive stage. On the public test set, gating plus
utterance windows cut ASR calls by about 80% of speech chunks. The cost is that
calm abuse is not transcribed by default; we state that as a limitation. An
opt-in fallback (`PIPELINE_ASR_FALLBACK=idle`) transcribes calm speech while the
CPU is idle.

**Why a 2-second buffer?**
Decision latency measured at the shell was p50 334 ms and p95 421 ms, with 98.9%
of decisions inside 2 s. Longer buffers make conversation feel unnatural.
Broadcast delay is about 7 s.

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
