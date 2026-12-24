# voice-clone

Speak any text in the voice of a short reference recording, from the
**VoiceCloner** window or the `voice-clone` command. Runs on the CPU; after
the one-time model download nothing leaves your machine.

![VoiceCloner: voice with preview player, style and speed, text, results](docs/voicecloner.png)

Built on [Chatterbox](https://github.com/resemble-ai/chatterbox) (Resemble AI,
MIT license), with extra work for Turkish and for clean, glitch-free output.
Four models to choose from:

| Model | Languages | Speed on a laptop CPU | Notes |
| --- | --- | --- | --- |
| Multilingual (default) | 23, Turkish included | ~15 s a sentence | Emotion and pace control |
| Multilingual v3 (`-m v3`) | 23, Turkish included | ~15 s a sentence | Newer: made to sound closer to the voice and more natural, with fewer invented sounds |
| English | English | ~15–20 s a sentence | The original Chatterbox |
| Turbo | English | ~6 s a sentence | Acts tags such as `[laugh]`, `[sigh]`, `[cough]`; no emotion or pace control |

Each model is downloaded (~3 GB) the first time it is used.

```sh
voice-clone add ~/Downloads/recording.mp3 john   # save a voice from any audio/video file
voice-clone -r john -p "Merhaba, nasılsın?"      # make it speak (-p plays it)
voice-clone train john ~/Downloads/interview.mp3 # optional: learn it from minutes of speech
```

## What it adds on top of Chatterbox

- **Voice library.** `add` takes any file ffmpeg can read and keeps its
  cleanest 10 seconds of speech: it starts and ends in a pause, and skips
  silence, steady noise and hum. It also reports the recording quality.
  `list` (with each voice's length and quality), `default`, `rename` and
  `remove` manage the saved voices.
- **Training on a voice.** `train` learns a voice from minutes of its
  speech instead of 10 seconds, which makes it sound closer and less
  metallic. See [Training a voice](#training-a-voice).
- **Natural rhythm.** The pause after a sentence depends on how it ends
  (shorter inside a long sentence, longer after a question, trailing dots
  or a paragraph) and varies a little each time. The gaps carry the same
  faint background as the pauses inside the speech, instead of dead
  silence that makes joined sentences sound gated.
- **Breathing.** The voice breathes in where a speaker does: before it
  starts, at a paragraph, at most sentence ends (seldom after a short one)
  and, after a long stretch without air, at a comma. A
  breath before a long sentence is deeper, and the pause around it is as
  long as the breath needs. The breaths are the voice's own: `add` and
  `train` take them out of the pauses of the recording (mouth clicks
  turned down, other noises left out, the room's hiss taken off) and keep
  them as `ref/NAME.breaths.wav` (listen to it); `breaths` does this for a
  voice added earlier. A voice without breaths in its recording gets synthetic
  ones. Chatterbox's own `[inhale]` tag does nothing in Turkish (tested).
  `--breath 0.5` is softer, `--breath 0` turns them off; in the window it is
  the **Breath** slider.
- **Sentences said together.** Short sentences of one paragraph are spoken
  in one go (up to about 10 seconds), so they link the way a speaker links
  them. Read one by one, every sentence started from the same neutral pitch
  and fell the same way at its end: measured, sentence pitch varied half as
  much as in real speech. Chatterbox-TTS-Extended batches sentences for the
  same reason.
- **Pauses without punctuation.** In a long run of words with no comma, a
  short breath is added where a speaker takes one: before words like
  "çünkü", "ama", "yani" and after clause endings like "gelince",
  "-dıktan sonra", "diye". `--no-breaks` turns it off.
- **Held sounds allowed.** Chatterbox stops a sentence as soon as one 40 ms
  speech sound repeats; real speech holds sounds all the time. Only 8
  repeats in a row count as stuck here.
- **Clean joins.** Chatterbox often keeps going after a sentence ends
  (breath, hiss, babble, sometimes louder than the speech). Each sentence is
  generated on its own and cut where the model's text alignment says the
  reading ended. The cutter was checked against Whisper transcripts, so it
  does not drop the last word. Sentences that come out cut off or garbled
  are generated again. Loudness is matched, long pauses are shortened and
  every cut is faded.
- **Turkish text.** Written forms are read as they are spoken:

  | Written | Spoken |
  | --- | --- |
  | `1.250,50 TL'ye` | bin iki yüz elli lira elli kuruşa |
  | `3. kat`, `XX. yüzyıl` | üçüncü kat, yirminci yüzyıl |
  | `%20'si`, `14:30'da` | yüzde yirmisi, on dört otuzda |
  | `07.12.2026` | yedi Aralık iki bin yirmi altı |
  | `120 m2`, `5 kg` | yüz yirmi metrekare, beş kilogram |
  | `Prof. Dr.`, `vb.` | Profesör Doktor, ve benzeri |

  Capital I and İ are lowercased the Turkish way; upstream reads `IŞIK` as
  "işik". Add `--literal` to read the text exactly as written.
- **Sentence splitting.** Abbreviations, initials and ordinals do not end a
  sentence, and headings and list items stay apart. Chinese and Japanese
  split at 。！？ and get their own pacing checks. Characters the model
  cannot read, such as emoji, are left out.
- **Models.** `-m v3` is the newer multilingual model: say the same text with
  both and keep the one that suits the voice. `-m english` and `-m turbo`
  switch to the English-only models; Turbo is about three times faster and
  acts tags in the text: `[laugh]`, `[chuckle]`, `[sigh]`, `[gasp]`,
  `[cough]`, `[whispering]` and more. The voice library, clean-up, takes and
  output formats work the same with every model.
- **Speed and delivery.** `--speed 1.25` (0.5–2.0) makes the result faster
  or slower at the same pitch. `--exclaim` says every sentence as an
  exclamation; with `-e 1.0 -c 0.3` it sounds angry. In the window these are
  the **Speed** slider and the **Angry** style.
- **Practical options.** `-n 3` makes several takes to pick from, and every
  run prints its seed, so `--seed N` reproduces a take exactly. Output can be
  `.mp3`, `.ogg` (Opus, which WhatsApp accepts), `.opus`, `.flac` or `.m4a`.
  Ctrl+C keeps the finished sentences. Tab completion is included.
- **A window.** `VoiceCloner` does all of this without the command line:
  a voice list with quality labels, a player for the voice and for the
  results, styles, speed, and results you can drag into a chat (see below).
- **Faster.** It uses one thread per physical core (at most 6) instead of
  every logical CPU. On a 4-core i5-1145G7 a sentence went from 65 s to 53 s;
  on a Core Ultra 7 255H from 38 s to 17 s. Set `VOICE_CLONE_THREADS` to
  override.

## Requirements

- Linux on x86-64. Tested on Devuan 6, which is based on Debian 13.
- Python 3.10 – 3.13 with the `venv` module, and `ffmpeg`.
- Optional: `paplay` or `mpv` for `-p`.
- For the window: GTK 3 for Python (`python3-gi`, `gir1.2-gtk-3.0`).
- About 2 GB of disk for the Python environment and 3 GB for the model.
- No GPU: the CPU-only build of PyTorch is installed.

On Debian or Ubuntu:

```sh
sudo apt install python3-venv ffmpeg
sudo apt install python3-gi gir1.2-gtk-3.0   # only for the window
```

## Install

```sh
git clone https://github.com/KaiserGcmn/voice-clone.git
cd voice-clone
./install.sh
```

`install.sh` creates `venv/` inside the clone and links `voice-clone` and
`VoiceCloner` into `~/.local/bin`. It also adds a "VoiceCloner" menu
entry and tab completion, which works in new terminals. Run it again to
repair or update.

The first `voice-clone` run downloads the model (~3 GB) into
`~/.cache/huggingface`. Later runs work offline.

## The window

Run `VoiceCloner` (or "VoiceCloner" in the application menu). Pick a
voice, type the text and press **Speak** (Ctrl+Enter). The voice list shows
each voice's length and quality, warns about noisy or short ones, and the ×
at the end of a row removes that voice. **Add voice…** saves a new voice
from any recording or video; the ⋮ menu sets the default voice or renames
one. Under the voice, its recording can be played with a seek line and a
playback volume; the player in **Results** plays the results the same way.
**Model** picks Multilingual, Multilingual v3, English or Turbo; with an English-only model the
language is set to English, and with Turbo the Emotion and Pace options are
greyed out because it has none.

**Style** (Natural, Calm, Lively, Angry) sets the delivery in one click.
Angry says every sentence as an exclamation with strong emphasis; the model
has no real emotion switch, so an angry reference recording makes it angrier
still. **Speed** makes the result faster or slower without changing the
pitch. The exact emotion, pace and variation values, takes, seed and the
rest are under **Options**. Each result can be played, shown in its folder,
moved to the trash, or dragged straight into a chat or a folder. The
settings are remembered in `~/.config/voice-clone/gui.json`.

The window drives the `voice-clone` command, so both give the same results;
**Details** shows the exact command and its output.

## Usage

```sh
voice-clone add talk.mp3 anna              # save a voice (best ~10 s is picked)
voice-clone add talk.mp3 anna -s 95        # use the part starting at 1:35
voice-clone list                           # saved voices, quality, the default
voice-clone rename some-long-name anna     # shorter name for a saved voice
voice-clone default anna                   # voice used when -r is not given
voice-clone breaths anna talk.mp3          # take anna's breaths from a recording

voice-clone "Bugün hava çok güzel."        # default voice, Turkish
voice-clone -l en "Notification received." # English (23 languages, see -h)
voice-clone -m turbo "Oh no [laugh] close one."  # fastest, English only
voice-clone -r anna -o hi.mp3 "Selam."     # pick voice and output file
voice-clone -r ~/clip.m4a "Merhaba."       # any recording, without saving it
voice-clone -n 3 -p "Hoş geldin."          # three takes, played in order
voice-clone --speed 1.2 "Biraz hızlı."     # faster, same pitch
voice-clone -e 1.0 -c 0.3 --exclaim "Yeter artık."   # angry delivery
voice-clone - < script.txt                 # long text from a file
```

`voice-clone -h` lists every option and gives tuning tips: `-e` for emotion,
`-c` for pacing, `-t` for randomness, `--pause` for the gap between
sentences, `--breath` for how audible the breaths are, `--speed` for a
faster or slower result (same pitch) and
`--exclaim` for a forceful, angry delivery (with `-e 1.0 -c 0.3`). By
default the output goes to `~/Downloads/clone_<time>.wav`.

### Training a voice

```sh
voice-clone train anna interview.mp3              # about 5 minutes on the CPU
voice-clone train anna part1.m4a part2.m4a -m 10  # more recordings, longer
voice-clone -r anna --untrained "Merhaba."        # compare with the untrained voice
```

Chatterbox speaks in two steps: T3 turns the text into speech tokens, and
S3Gen turns those into sound in the reference voice. From 10 seconds S3Gen
can only approximate the timbre. `train` cuts the recordings into phrases,
leaves out phrases of another voice, music or noise, and fits S3Gen to the
rest with small low-rank (LoRA) layers; the original weights are not
changed. It checks itself on phrases it does not train on and keeps the
best step, so a longer run can not make it worse. It also averages the
voice's speaker embeddings over all of its speech. Digital silence from a
noise gate is not learned.

The result, `ref/NAME.tune.pt` (a few MB), is used automatically whenever
the voice speaks with a multilingual or the English model (Turbo has an
S3Gen of its own), also in the window (⋮ → **Train this voice…**). `list`
marks trained voices. Training needs only the S3Gen part of the model
(1 GB), uses one thread per CPU core, and 2-10 minutes of clear speech of
one person works best.

### A good reference recording

- One speaker, with no music, echo or background noise.
- 10 or more seconds of natural speech. The model uses 10 seconds.
- The speaking style carries over: a shouted reference gives shouted output.

## Responsible use

Only clone your own voice or a voice you have permission to use. Chatterbox
adds an imperceptible [Perth](https://github.com/resemble-ai/Perth)
watermark to every output. Saved voices live in `ref/`, which git ignores,
so they are never committed.

## License

MIT, see [LICENSE](LICENSE). Chatterbox and its model weights are MIT
licensed by Resemble AI.
