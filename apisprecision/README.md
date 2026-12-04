# ApisPrecision Argon v3.5 — Cattail Ridge Precision Apiary Simulator

A single-file HTML5 game (`index.html`) that teaches precision beekeeping through one simulated
year at a 15-colony apiary in Poolesville, MD. Open `index.html` in Chrome, Edge or Safari. It needs
an internet connection for Tailwind, Chart.js and Google Fonts (CDN). Voice input (the 🎙️ Talk button)
needs the page served over `https://` or `http://localhost`, e.g. `python3 -m http.server` in this folder.

## Assessment of the original build instruction

The original spec is technically complete: GDD engine, 15 instrumented colonies, IPM rules, 8 tabs,
sensor fusion. As a **learning medium** it fails in two ways.

### 1. Too cluttered, too hard to learn

| Problem in the original spec | Effect on a new player |
|---|---|
| All 8 tabs, 6 KPI cards, 15 hive cards, bulk actions, 3 map modes and 10 treatments are visible from minute one. | No obvious starting point. The player doesn't know what matters this week. |
| Jargon is never defined: GDD, Sine-50, VSH, OAV, FFT, SHB, propolis envelope, quilt vent, dew point. | Terms the game depends on are meaningless to a beginner. |
| Each hive card carries ~15 raw readings. | Data without interpretation. A beginner can't tell a healthy hive from a dying one. |
| Failure rules (Formic above 84°F, Apiguard with supers, syrup in winter, >3 inspections) are only punishments. | The player loses colonies without learning *why*, or what the rule was. |
| The Telemetry tab puts charts, a fusion matrix, a 6-step protocol, 8 treatments and a comb canvas on one page. | The real-world workflow (observe → inspect → act) is invisible. |
| Time can advance without any explanation of what happened. | Cause and effect are lost. |

### 2. No interactive voice
The spec has Web Audio sound effects but no spoken teaching and no way to ask a question. A
training tool for people working with their hands (and eventually in gloves, at a hive) benefits
from a coach that talks and listens.

## What the rebuild changes

**Learnability (progressive disclosure)**
- **Learning path / Training mode.** Stations unlock one lesson at a time (Apiary → Telemetry →
  Sensor Academy → CV → Honey House → VSH Lab → Weather → Winter). Weather is always open as a
  reference. Expert mode unlocks everything and turns off safety checks.
- **Guided tours** with a spotlight on every screen, narrated step by step (🎓 Guided tour, or say "tour").
- **"Start here" banner.** The single most important job this week, ranked by lethality (starvation
  before a missing mouse guard), with a one-tap Fix button.
- **Every screen states its purpose** in one sentence, with a 🔊 Explain button.
- **Plain-English diagnosis.** Each colony card shows one status color, one line saying what's wrong
  and one suggested fix. The 15 raw readings are tucked under "All readings".
- **Telemetry split into 4 numbered steps** that mirror real practice: Observe → Inspect → Act → Comb & hardware.
- **Traffic lights on every treatment** for *this week's* weather and *this* colony (green = good
  timing, amber = works poorly, red = harmful, ⛔ = impossible), with the reason.
- **Coach checks (Training mode).** Risky actions pause with an explanation of the rule. You can still
  "learn the hard way".
- **Weekly recap.** After every week: what happened, why, this week's weather and bloom, your priorities.
- **Tap-to-define glossary.** Every dotted term opens a definition with 🔊 read-aloud; the full
  searchable glossary is in the 📖 Field Guide.
- **Field Guide**: quick start, season calendar, treatment rules table, glossary, voice commands, settings.

**Interactive voice (Coach Argo)**
- **Speaks** (Web Speech `speechSynthesis`): tours, recaps, coach checks, glossary, hive reports,
  acoustic descriptions. Voice, speaking rate and narration are all adjustable. Long text is chunked by
  sentence to avoid browser cut-offs.
- **Listens** (Web Speech recognition, push-to-talk: 🎙️ Talk or the `V` key). The same parser handles
  typed questions in the Ask box, so browsers without speech recognition still get every command.
  - "What should I do?" · "Explain GDD" · "What is VSH?"
  - "Hive 12 status" · "How is Willow Grove?" · "Listen to hive 3"
  - "Apply fondant to hive 12" · "Treat hive 4 with formic" · "Open the vent on hive 7"
  - "Go to weather" · "Tour" · "Next week" · "Auto sim" · "Pause" · "Repeat" · "Stop"
  - "Note: saw the queen, solid brood" — a **voice field note**. It is tagged by keyword NLP and
    cross-checked against the sensors, which teaches the "voice log bias vs. ground truth" lesson in play.

## Round 2: the game teaches the precision method through play

**Request:** "The game must learn about the precision way and teach that method through game play."
Read two ways, and both are built: (a) the game is built around how precision beekeeping actually
works, so the player *practises* it rather than reading about it; (b) the game learns about the
player and adapts its teaching.

**Problem with round 1:** the coach was omniscient. Every card showed the true mite level and the
true diagnosis with a one-tap fix, so the player only followed instructions. There was nothing to
practise.

### The precision loop is now the core gameplay: Monitor → Alert → Diagnose → Act → Verify
- **Monitor.** Sensors can't see Varroa. Mite levels are only known from a **🧫 mite wash** ($1, one
  opening, warm weeks only). Cards, the yard map, voice reports and the winter projection show the
  *last wash*, marked stale after 8 weeks. The final audit at Week 52 uses the true counts.
- **Alert.** Sensor anomalies open **cases** on the new **🧭 Precision Case Board**. An alert states
  only the symptom ("Internal humidity 88% in a cold week"), never the cause. Nine real causes are
  modelled (starvation, condensation, Varroa, swarm prep, congestion, queenless, drone layer,
  robbing, beetles), plus three **false alarms** (nectar curing, a displaced probe, orientation
  flights) that look like real problems.
- **Diagnose.** A diagnosis window with the six data streams. Each stream you turn on shows its
  reading and adds evidence confidence. You can open the hive (costs an opening). You then pick the
  cause from four look-alikes; a wrong pick explains how that cause would have shown in the data.
  Argo's fused verdict stays hidden (selected colony, Telemetry, voice, acoustic caption) until you
  have diagnosed.
- **Act.** You choose a targeted action from the right fixes plus plausible wrong ones, with weather
  traffic lights. The new **🚪 entrance reducer** is the robbing fix.
- **Verify.** One week later a before/after check shows whether the data moved. If it didn't, the
  case goes back to Act.

### The game learns the player: an adaptive skill model
Every choice is graded against six habits: 📡 Monitor, 🔎 Diagnose, 🎯 Target, ⏱️ Timing, 🤲 Minimal
disturbance, ✔️ Verify. The model is a recency-weighted average over the last ~12 graded choices.
Some examples:
- Blanket treatment with no wash: Target 0.
- Treating a false alarm: Target 0.
- Formic above 84°F: Timing 0.
- Opening a hive when the sensors had already proved the cause: Minimal 0.2.
- Never verifying a fix: Verify 0.

Each habit has a support level that **changes as the player does**:
- **Guided:** ★ marks the best stream and action; every reading is explained.
- **Hints:** readings explained, nothing marked.
- **Independent:** raw data only; coach checks are skipped for a mastered Timing habit.

After three clean first-try diagnoses of a pattern, at Independent level, Argo auto-triages that
pattern. Level-ups and slips are announced by voice. The **Argo's read on you** panel names the
strongest and weakest habits. Each weekly recap lists the graded choices and one "Coach focus" habit.

The **Precision Index** (average of the habits) is in the header. Final rank = 60% expected winter
survival + 40% Precision Index. The skill profile carries over into a new year.

Also added:
- a briefing step and a Field Guide chapter on the method;
- tour steps for the case board and the skills panel;
- glossary terms (precision, method, threshold, alert, verify, reducer);
- voice intents: "diagnose hive 7", "any alerts", "verify", "log and monitor", "take a mite wash on
  hive 4", "install a reducer", "precision score".

## Everything from the original spec is kept
Single file; Tailwind CDN; Chart.js 4.4.1; Inter + JetBrains Mono; 60/30 FPS canvases; Web Audio
SFX with mute; `localStorage` save; no `alert/confirm/prompt`. The game starts January 1 (Week 1,
0.0 GDD) and runs to Week 52 with 15 colonies, each carrying every field the spec lists. It uses the
exact Single-Sine Base-50 GDD formula and the Maryland bloom milestones (35 → 2,750 GDD). The launch
briefing chooses the September target configuration and Manual / Auto-Sim (3.5 s) / Sensor Academy
start. The failure mechanics are all in: over-inspection, Formic flash above 84°F, Apiguard
60–105°F and supers, OAV broodless 98%, Norroa at Dandelion, winter syrup vs. fondant, mouse guards
by Week 39, quilt vent condensation above 85% RH, 480 Hz piping and swarms, drone-laying queens. So
are all 8 tabs and every feature listed for them: yard map with 3 views, 6 KPIs, filters, bulk
actions, 3 telemetry charts plus Listen, the synthesis matrix, the 6-step inspection, the IPM suite,
the comb canvas, 6 sensor streams with 24-h simulators and blind spots, 8 fusion scenarios
(28% → 99% confidence), a 6-case quiz (+$50 each), the YOLO landing board (+$15 per pest), the
72-hour harvest window, extractor, provenance, pricing, AI campaigns, the FKB assay, grafting,
requeening, weather station, GDD tracker, phenology timeline and the overwintering scorecard with
Beekeeper Rank.

## Balance check (headless, 3 seeds)
- Hands-off player: 1–3 of 15 colonies survive, Precision Index 0.
- A player who works every alert through the precision loop and keeps washes fresh: 15/15 alive,
  82–91% expected winter survival, Precision Index 95–98.
