# voice-clone

Speak any text in the voice of a short reference recording, from the
command line. Runs on the CPU; after the one-time model download nothing
leaves your machine.

Built on [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox)
(Resemble AI, MIT license, 23 languages), with extra work for Turkish and for
clean, glitch-free output.

```sh
voice-clone add ~/Downloads/recording.mp3 john   # save a voice from any audio/video file
voice-clone -r john -p "Merhaba, nasılsın?"      # make it speak (-p plays it)
```

## What it adds on top of Chatterbox

- **Voice library.** `add` takes any file ffmpeg can read and keeps its
  cleanest 10 seconds of speech: it starts and ends in a pause, and skips
  silence, steady noise and hum. It also reports the recording quality.
  `list`, `default` and `remove` manage the saved voices.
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
  sentence, and headings and list items stay apart. Characters the model
  cannot read, such as emoji, are left out.
- **Practical options.** `-n 3` makes several takes to pick from, and every
  run prints its seed, so `--seed N` reproduces a take exactly. Output can be
  `.mp3`, `.ogg`, `.opus`, `.flac` or `.m4a`. Ctrl+C keeps the finished
  sentences. Tab completion is included.
- **Faster on hybrid CPUs.** It uses 6 threads instead of every core. On a
  Core Ultra 7 255H this took a sentence from 38 s down to 17 s.

## Requirements

- Linux on x86-64. Tested on Devuan 6, which is based on Debian 13.
- Python 3.10 – 3.13 with the `venv` module, and `ffmpeg`.
- Optional: `paplay` or `mpv` for `-p`.
- About 2 GB of disk for the Python environment and 3 GB for the model.
- No GPU: the CPU-only build of PyTorch is installed.

On Debian or Ubuntu:

```sh
sudo apt install python3-venv ffmpeg
```

## Install

```sh
git clone https://github.com/KaiserGcmn/voice-clone.git
cd voice-clone
./install.sh
```

`install.sh` creates `venv/` inside the clone and links `voice-clone` into
`~/.local/bin`. It also installs tab completion, which works in new terminals.
Run it again to repair or update.

The first `voice-clone` run downloads the model (~3 GB) into
`~/.cache/huggingface`. Later runs work offline.

## Usage

```sh
voice-clone add talk.mp3 anna              # save a voice (best ~10 s is picked)
voice-clone add talk.mp3 anna -s 95        # use the part starting at 1:35
voice-clone list                           # saved voices and the default
voice-clone default anna                   # voice used when -r is not given

voice-clone "Bugün hava çok güzel."        # default voice, Turkish
voice-clone -l en "Notification received." # English (23 languages, see -h)
voice-clone -r anna -o hi.mp3 "Selam."     # pick voice and output file
voice-clone -r ~/clip.m4a "Merhaba."       # any recording, without saving it
voice-clone -n 3 -p "Hoş geldin."          # three takes, played in order
voice-clone - < script.txt                 # long text from a file
```

`voice-clone -h` lists every option and gives tuning tips: `-e` for emotion,
`-c` for pacing, `-t` for randomness and `--pause` for the gap between
sentences. By default the output goes to `~/Downloads/clone_<time>.wav`.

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
