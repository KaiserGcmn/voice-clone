#!/usr/bin/env python3
"""VoiceCloner: a window for voice-clone (GTK 3).

Runs in the system Python (it needs python3-gi, not the project venv) and
drives the voice-clone command, so the window and the command always behave
the same. Only voice_clone.py's stdlib helpers (voice list, languages) are
imported here; the model runs in the voice-clone process.
"""
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

try:
    import gi
    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import GLib
    GLib.set_prgname("VoiceCloner")  # before GTK starts: it names the window class
    from gi.repository import Gdk, Gio, Gtk, Pango
except (ImportError, ValueError):
    sys.exit("VoiceCloner needs GTK 3 for Python "
             "(Debian/Ubuntu: sudo apt install python3-gi gir1.2-gtk-3.0)")
try:
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
except (ImportError, ValueError):
    Gst = None

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import voice_clone as vc  # noqa: E402  (stdlib-only at import time)

CLI = os.path.join(HERE, "voice-clone")
APP_ID = "io.github.KaiserGcmn.VoiceCloner"
CONFIG = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"),
                      "voice-clone", "gui.json")
FORMATS = [("ogg", "OGG (WhatsApp)"), ("mp3", "MP3"), ("wav", "WAV"),
           ("m4a", "M4A"), ("opus", "Opus"), ("flac", "FLAC")]
# option, label, lowest, highest, step, default, tooltip
SLIDERS = [
    ("exaggeration", "Emotion", 0.25, 1.0, 0.05, 0.5,
     "How lively and emphatic the delivery is. Higher is livelier and a bit faster."),
    ("cfg", "Pace", 0.0, 1.0, 0.05, 0.5,
     "Lower is slower and calmer; higher sticks closer to the voice and its pacing."),
    ("temperature", "Variation", 0.3, 1.2, 0.05, 0.8,
     "Lower is steadier but flatter; higher is livelier but can skip or slur words."),
    ("pause", "Pause", 0.0, 1.5, 0.05, 0.4,
     "Silence between sentences, in seconds."),
    ("breath", "Breath", 0.0, 2.0, 0.1, 1.0,
     "How audible the breaths are, taken before sentences and in long pauses as a speaker "
     "does. 0 turns them off."),
]
# One-click delivery presets for the first three sliders. Chatterbox's own
# advice: expressive speech = higher exaggeration and lower cfg; calmer =
# lower exaggeration and a slightly higher cfg.
STYLES = [
    ("natural", "Natural", {"exaggeration": 0.5, "cfg": 0.5, "temperature": 0.8}),
    ("calm", "Calm", {"exaggeration": 0.3, "cfg": 0.55, "temperature": 0.8}),
    ("lively", "Lively", {"exaggeration": 0.7, "cfg": 0.3, "temperature": 0.8}),
    # + every sentence said as an exclamation (--exclaim): measured higher and
    # wider pitch and more vocal effort; exaggeration above 1.0 added nothing
    ("angry", "Angry", {"exaggeration": 1.0, "cfg": 0.3, "temperature": 0.8}),
]
WEAK = ("noisy", "short", "clipping")  # voice-clone list labels worth a warning
MODEL_NAMES = [("multilingual", "Multilingual"), ("v3", "Multilingual v3"), ("english", "English"),
               ("turbo", "Turbo")]
TEXT_HINT = "Type or paste the text to speak…"
DEFAULTS = {
    "voice": None, "lang": "tr", "format": "ogg", "folder": os.path.expanduser("~/Downloads"),
    "exaggeration": 0.5, "cfg": 0.5, "temperature": 0.8, "pause": 0.4, "speed": 1.0,
    "breath": 1.0,
    "takes": 1, "literal": False, "raw": False, "play": True, "volume": 1.0,
    "size": [640, 760], "style": "", "model": "multilingual",
}
# Colours of the desktop theme: black, off-white text, steel labels, an
# ice -> cobalt blue accent; green/amber/red only for done/warning/error.
CSS = b"""
/* text colour and no shadows: a light theme would put dark text on the black */
.vc-window { background-color: #000000; color: #e6e9ec; }
.vc-window * { text-shadow: none; -gtk-icon-shadow: none; }

.vc-card {
  background-color: #06080b;
  border: 1px solid rgba(169, 187, 197, 0.12);
  border-radius: 12px;
  padding: 12px 14px;
  transition: border-color 170ms cubic-bezier(0, 0, 0.2, 1), box-shadow 170ms cubic-bezier(0, 0, 0.2, 1);
}
.vc-card.vc-focus {
  border-color: rgba(90, 169, 255, 0.55);
  box-shadow: 0 0 0 1px rgba(90, 169, 255, 0.15);
}
.vc-section { color: #a9bbc5; font-size: 8pt; font-weight: bold; letter-spacing: 2px; }
.vc-dim, .vc-time { color: rgba(169, 187, 197, 0.78); }
.vc-field { color: #a9bbc5; }
.vc-hint { color: rgba(169, 187, 197, 0.45); }
.vc-sep { background-color: rgba(169, 187, 197, 0.10); min-height: 1px; }

.vc-card scrolledwindow, .vc-card viewport, .vc-card list { background-color: transparent; color: #e6e9ec; }
.vc-card textview, .vc-card textview text {
  background-color: transparent;
  color: #e6e9ec;
  caret-color: #5aa9ff;
}
.vc-card textview text selection { background-color: #18345f; color: #f5f6f8; }

/* fields: voice picker, combo boxes, entries */
.vc-picker, .vc-card combobox button.combo, .vc-card entry {
  background-color: #000000;
  color: #e6e9ec;
  background-image: none;
  border: 1px solid rgba(169, 187, 197, 0.22);
  border-radius: 8px;
  box-shadow: none;
  transition: border-color 170ms cubic-bezier(0, 0, 0.2, 1), background-color 170ms cubic-bezier(0, 0, 0.2, 1);
}
.vc-picker { padding: 6px 10px; }
.vc-picker:hover, .vc-card combobox button.combo:hover, .vc-card entry:focus {
  border-color: rgba(90, 169, 255, 0.6);
  background-color: #040a14;
}
.vc-picker:checked { border-color: #5aa9ff; background-color: #071225; }

popover.vc-pop {
  background-color: #05070a;
  color: #e6e9ec;
  border: 1px solid rgba(90, 169, 255, 0.35);
  border-radius: 10px;
  padding: 4px;
}
popover.vc-pop list { background-color: transparent; color: #e6e9ec; }
popover.vc-pop row { border-radius: 7px; transition: background-color 170ms cubic-bezier(0, 0, 0.2, 1); }
popover.vc-pop row:hover { background-color: rgba(90, 169, 255, 0.08); }
popover.vc-pop row:selected { background-color: #18345f; box-shadow: inset 3px 0 #5aa9ff; }
popover.vc-pop row:selected label { color: #f5f6f8; }

/* buttons */
.vc-round, .vc-outline, .vc-flat, .vc-x {
  background-image: none;
  box-shadow: none;
  transition: all 170ms cubic-bezier(0, 0, 0.2, 1);
}
.vc-round {
  border-radius: 9999px;
  min-width: 32px;
  min-height: 32px;
  padding: 0;
  background-color: transparent;
  border: 1px solid rgba(90, 169, 255, 0.45);
  color: #b5e4ff;
}
.vc-round:hover { background-color: rgba(90, 169, 255, 0.14); border-color: #5aa9ff; }
.vc-round.vc-filled {
  min-width: 38px;
  min-height: 38px;
  border-color: transparent;
  color: #f5f6f8;
  background-image: linear-gradient(135deg, #5aa9ff, #2a5db0 70%, #1e3fae);
}
.vc-round.vc-filled:hover { background-image: linear-gradient(135deg, #7dbcff, #3168bf 70%, #2348b8); }
.vc-round:disabled {
  border-color: rgba(169, 187, 197, 0.15);
  color: rgba(169, 187, 197, 0.35);
  background-image: none;
}
.vc-outline {
  background-color: transparent;
  border: 1px solid rgba(90, 169, 255, 0.45);
  border-radius: 8px;
  color: #e6e9ec;
  padding: 4px 12px;
}
.vc-outline:hover { background-color: rgba(90, 169, 255, 0.12); border-color: #5aa9ff; }
.vc-flat {
  background-color: transparent;
  border: 1px solid transparent;
  border-radius: 8px;
  color: #a9bbc5;
}
.vc-flat:hover, .vc-flat:checked { background-color: rgba(255, 255, 255, 0.06); color: #f5f6f8; }
.vc-x {
  background-color: transparent;
  border: none;
  border-radius: 9999px;
  min-width: 24px;
  min-height: 24px;
  padding: 0;
  color: rgba(169, 187, 197, 0.55);
}
.vc-x:hover { background-color: rgba(90, 169, 255, 0.16); color: #b5e4ff; }

button.vc-speak {
  min-height: 42px;
  border-radius: 10px;
  border: none;
  color: #f5f6f8;
  font-weight: bold;
  letter-spacing: 3px;
  background-image: linear-gradient(to right, #1e3fae, #2a5db0 35%, #3d8bff 75%, #5aa9ff);
  box-shadow: inset 0 1px rgba(181, 228, 255, 0.35);
  transition: all 170ms cubic-bezier(0, 0, 0.2, 1);
}
button.vc-speak:hover {
  background-image: linear-gradient(to right, #2348b8, #3168bf 35%, #4f98ff 75%, #7dbcff);
}
button.vc-speak:active {
  background-image: linear-gradient(to right, #1a3696, #24529c 35%, #3579e0 75%, #4d97e6);
}
button.vc-speak.vc-running {
  background-image: none;
  background-color: transparent;
  border: 1px solid #5aa9ff;
  color: #b5e4ff;
  box-shadow: none;
}
button.vc-speak.vc-running:hover { background-color: rgba(90, 169, 255, 0.12); }

/* progress and seek lines */
progressbar.vc-progress text { color: #a9bbc5; }
progressbar.vc-progress trough {
  min-height: 6px;
  border-radius: 3px;
  background-color: rgba(169, 187, 197, 0.10);
}
progressbar.vc-progress progress {
  min-height: 6px;
  border-radius: 3px;
  background-color: transparent;
  background-image: linear-gradient(to right, #1e3fae, #3d8bff, #b5e4ff);
}
scale.vc-seek trough, .vc-options scale trough {
  min-height: 4px;
  border-radius: 2px;
  background-color: rgba(169, 187, 197, 0.16);
}
scale.vc-seek highlight, .vc-options scale highlight {
  border-radius: 2px;
  background-image: linear-gradient(to right, #2a5db0, #5aa9ff, #b5e4ff);
}
scale.vc-seek slider {
  min-width: 12px;
  min-height: 12px;
  margin: -6px;
  border: none;
  background-color: #f5f6f8;
  box-shadow: 0 0 0 3px rgba(90, 169, 255, 0.35);
}
scale.vc-seek slider:hover { box-shadow: 0 0 0 5px rgba(90, 169, 255, 0.35); }
scale.vc-seek:disabled highlight { background-image: none; background-color: rgba(169, 187, 197, 0.2); }
scale.vc-seek:disabled slider { background-color: rgba(169, 187, 197, 0.35); box-shadow: none; }

/* results */
.vc-results row {
  border-radius: 10px;
  transition: background-color 170ms cubic-bezier(0, 0, 0.2, 1);
}
.vc-results row:hover { background-color: rgba(90, 169, 255, 0.06); }
.vc-results row.vc-current { background-color: rgba(24, 52, 95, 0.55); box-shadow: inset 3px 0 #5aa9ff; }
.vc-title { font-weight: bold; color: #e6e9ec; }
.vc-sub { color: rgba(169, 187, 197, 0.8); font-size: 9pt; }

/* status line */
.vc-status { color: #a9bbc5; }
.vc-status.vc-ok { color: #8ac5a5; }
.vc-status.vc-warn { color: #dcb877; }
.vc-status.vc-error { color: #e5646e; }

.vc-window expander title { color: #a9bbc5; transition: color 170ms cubic-bezier(0, 0, 0.2, 1); }
.vc-window expander title:hover { color: #e6e9ec; }
.vc-window expander title arrow { color: #5aa9ff; }
.vc-log, .vc-log text {
  font-family: monospace;
  font-size: 9pt;
  background-color: transparent;
  color: #a9bbc5;
}

/* The theme's click ripple scales button backgrounds to 1000 %, which shows
   only the middle of a gradient: draw ours at full size. */
button.vc-speak, button.vc-speak:hover, button.vc-speak:active,
.vc-round.vc-filled, .vc-round.vc-filled:hover,
progressbar.vc-progress progress, scale.vc-seek highlight, .vc-options scale highlight {
  background-size: 100% 100%;
  background-position: left top;
  background-repeat: no-repeat;
}
.vc-options scale slider {
  min-width: 12px;
  min-height: 12px;
  margin: -6px;
  border: none;
  border-radius: 9999px;
  background-image: none;
  -gtk-icon-source: none;
  background-color: #f5f6f8;
  box-shadow: 0 0 0 3px rgba(90, 169, 255, 0.35);
}
.vc-options scale slider:hover { box-shadow: 0 0 0 5px rgba(90, 169, 255, 0.35); }
.vc-options scale value { color: #a9bbc5; }
.vc-options scale:disabled, .vc-field:disabled { opacity: 0.35; }  /* Turbo: no Emotion/Pace */
.vc-card combobox:disabled { opacity: 0.55; }  /* English-only model: language fixed */
"""


def load_config() -> dict:
    """Settings from gui.json; a value of the wrong kind (edited by hand, or
    from an older version) falls back to its default."""
    cfg = dict(DEFAULTS)
    try:
        with open(CONFIG, encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return cfg
    if not isinstance(saved, dict):
        return cfg
    for k, v in saved.items():
        d = DEFAULTS.get(k, ...)
        if d is ... or isinstance(v, bool) != isinstance(d, bool):
            continue
        if k == "voice":
            ok = v is None or isinstance(v, str)
        elif k == "size":
            ok = (isinstance(v, list) and len(v) == 2
                  and all(isinstance(n, (int, float)) and not isinstance(n, bool)
                          and 0 < n <= 20000 for n in v))
            v = [int(n) for n in v] if ok else v
        elif isinstance(d, float):
            ok = isinstance(v, (int, float)) and v == v  # not nan
            v = float(v) if ok else v
        else:
            ok = isinstance(v, type(d))
        if ok:
            cfg[k] = v
    return cfg


def save_config(cfg: dict) -> None:
    try:
        os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
        tmp = CONFIG + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=1)
        os.replace(tmp, CONFIG)
    except OSError:
        pass


def duration(path: str) -> float | None:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", path], capture_output=True, text=True,
                           errors="replace")
        return float(r.stdout.strip())
    except (OSError, ValueError):
        return None


def mmss(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def show_in_folder(path: str) -> None:
    """Open the file manager with the file selected (folder only as a fallback)."""
    try:
        bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        method = "ShowFolders" if os.path.isdir(path) else "ShowItems"  # a folder: open it
        bus.call_sync("org.freedesktop.FileManager1", "/org/freedesktop/FileManager1",
                      "org.freedesktop.FileManager1", method,
                      GLib.Variant("(ass)", ([Gio.File.new_for_path(path).get_uri()], "")),
                      None, Gio.DBusCallFlags.NONE, 3000, None)
    except GLib.Error:
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        Gio.AppInfo.launch_default_for_uri(Gio.File.new_for_path(folder).get_uri(), None)


class Job:
    """A voice-clone process whose output arrives line by line on the main loop."""

    def __init__(self, args, stdin_text=None, on_out=None, on_err=None, on_done=None):
        self.on_out, self.on_err, self.on_done = on_out, on_err, on_done
        self.stopping = False
        flags = Gio.SubprocessFlags.STDOUT_PIPE | Gio.SubprocessFlags.STDERR_PIPE
        launcher = Gio.SubprocessLauncher.new(flags)
        launcher.setenv("PYTHONUNBUFFERED", "1", True)  # each saved take shows up at once
        launcher.set_cwd(HERE)
        tmp = None
        if stdin_text is not None:
            fd, tmp = tempfile.mkstemp(prefix="voicecloner-", suffix=".txt")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(stdin_text)
            launcher.set_stdin_file_path(tmp)
        try:
            self.proc = launcher.spawnv(args)
        finally:
            if tmp:
                os.remove(tmp)  # the child already has it open
        self.pending = 3  # stdout EOF, stderr EOF, exit
        self.code = None
        self.streams = [self._read(self.proc.get_stdout_pipe(), on_out),
                        self._read(self.proc.get_stderr_pipe(), on_err)]
        self.proc.wait_async(None, self._exited)

    def _read(self, pipe, handler):
        stream = Gio.DataInputStream.new(pipe)

        def got(src, res):
            try:
                line, _ = src.read_line_finish_utf8(res)
            except GLib.Error:
                line = None
            if line is None:
                self._finish_one()
                return
            try:
                if handler:
                    handler(line)
            finally:  # a failing handler must not leave the job hanging
                src.read_line_async(GLib.PRIORITY_DEFAULT, None, got)

        stream.read_line_async(GLib.PRIORITY_DEFAULT, None, got)
        return stream

    def _exited(self, proc, res):
        try:
            proc.wait_finish(res)
        except GLib.Error:
            pass
        self.code = proc.get_exit_status() if proc.get_if_exited() else 128 + proc.get_term_sig()
        self._finish_one()

    def _finish_one(self):
        self.pending -= 1
        if self.pending == 0 and self.on_done:
            self.on_done(self.code)

    def stop(self):
        """First call: Ctrl+C (finished sentences are kept). Second call: kill."""
        if self.stopping:
            self.proc.force_exit()
        else:
            self.stopping = True
            self.proc.send_signal(signal.SIGINT)


class Player:
    """Plays a file (or a queue of files) with pause, seeking and volume.

    path is the loaded file (None when stopped) and playing is False while it
    is paused. After the last file ends it stays loaded at the start, ready to
    play again. changed() is called on every change.
    """

    def __init__(self, changed):
        self.changed = changed
        self.path, self.queue, self.playing = None, [], False
        self.volume = 1.0
        self.pb, self.proc = None, None
        if Gst is not None:
            Gst.init(None)
            self.pb = Gst.ElementFactory.make("playbin", None)
        if self.pb is not None:
            self.pb.set_property("flags", 0x2)  # audio only
            bus = self.pb.get_bus()
            bus.add_signal_watch()
            bus.connect("message", self._message)

    @property
    def can_seek(self) -> bool:
        return self.pb is not None

    def play(self, paths):
        self._halt()
        self.queue = list(paths)
        self._next()

    def toggle(self):
        """Pause or resume the loaded file (without GStreamer: stop)."""
        if self.path is None:
            return
        if self.pb is None:
            self.stop()
            return
        self.playing = not self.playing
        self.pb.set_state(Gst.State.PLAYING if self.playing else Gst.State.PAUSED)
        self.changed()

    def stop(self):
        self.queue = []
        self._halt()
        self.path, self.playing = None, False
        self.changed()

    def seek(self, seconds: float):
        if self.pb is not None and self.path is not None:
            self.pb.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.ACCURATE,
                                int(max(seconds, 0.0) * Gst.SECOND))

    def position(self):
        """(position, length) in seconds, or None while nothing is loaded."""
        if self.pb is None or self.path is None:
            return None
        ok_len, length = self.pb.query_duration(Gst.Format.TIME)
        if not ok_len or length <= 0:
            return None
        ok_pos, pos = self.pb.query_position(Gst.Format.TIME)
        return (pos / Gst.SECOND if ok_pos else 0.0), length / Gst.SECOND

    def set_volume(self, volume: float):
        self.volume = volume
        if self.pb is not None:
            self.pb.set_property("volume", volume)

    def _halt(self):
        if self.pb is not None:
            self.pb.set_state(Gst.State.NULL)
        if self.proc is not None:
            proc, self.proc = self.proc, None
            proc.force_exit()

    def _next(self):
        self.path = self.queue.pop(0) if self.queue else None
        self.playing = self.path is not None
        if self.path is not None:
            if self.pb is not None:
                self.pb.set_property("uri", Gio.File.new_for_path(self.path).get_uri())
                self.pb.set_property("volume", self.volume)
                self.pb.set_state(Gst.State.PLAYING)
            else:
                self._spawn(self.path)
        self.changed()

    def _spawn(self, path):
        for cmd in (["mpv", "--no-video", "--really-quiet", path],
                    ["ffplay", "-v", "error", "-nodisp", "-autoexit", path]):
            if GLib.find_program_in_path(cmd[0]):
                proc = Gio.Subprocess.new(cmd, Gio.SubprocessFlags.NONE)
                self.proc = proc
                proc.wait_async(None, lambda p, r: p is self.proc and self._ended())
                return
        self.path, self.playing = None, False

    def _ended(self):
        self.proc = None
        self._next()

    def _message(self, bus, msg):
        if msg.type == Gst.MessageType.EOS:
            if self.queue:
                self.pb.set_state(Gst.State.NULL)
                self._next()
            else:  # keep it loaded at the start, ready to play again
                self.pb.set_state(Gst.State.PAUSED)
                self.pb.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH, 0)
                self.playing = False
                self.changed()
        elif msg.type == Gst.MessageType.ERROR:  # e.g. the file was deleted: go on
            self.pb.set_state(Gst.State.NULL)
            self.path, self.playing = None, False
            if self.queue:
                self._next()
            else:
                self.changed()


class VoicePicker(Gtk.MenuButton):
    """The voice drop-down. Each row shows the voice's length and quality and
    ends in a × that removes the voice."""

    def __init__(self, on_changed, on_remove):
        super().__init__(hexpand=True)
        self.get_style_context().add_class("vc-picker")
        self.on_changed, self.on_remove = on_changed, on_remove
        self.active = None
        if self.get_child() is not None:
            self.remove(self.get_child())
        box = Gtk.Box(spacing=6)
        self.label = Gtk.Label(xalign=0)
        self.label.set_ellipsize(Pango.EllipsizeMode.END)
        box.pack_start(self.label, True, True, 0)
        box.pack_start(Gtk.Image.new_from_icon_name("pan-down-symbolic", Gtk.IconSize.BUTTON),
                       False, False, 0)
        self.add(box)
        self.list = Gtk.ListBox(selection_mode=Gtk.SelectionMode.SINGLE)
        self.list.set_activate_on_single_click(True)
        self.list.connect("row-activated", self._activated)
        self.scroll = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER)
        self.scroll.set_propagate_natural_height(True)
        self.scroll.set_max_content_height(440)
        self.scroll.add(self.list)
        self.scroll.show_all()
        pop = Gtk.Popover()
        pop.get_style_context().add_class("vc-pop")
        pop.add(self.scroll)
        self.set_popover(pop)
        self.connect("toggled", self._opened)

    def _opened(self, *_):
        if self.get_active():  # as wide as the button
            self.scroll.set_size_request(max(self.get_allocated_width() - 12, 320), -1)
            row = self._row(self.active)
            if row is not None:
                row.grab_focus()

    def set_items(self, items, active):
        """items: (name, detail, is_default) per voice. Does not call on_changed."""
        for row in self.list.get_children():
            self.list.remove(row)
        for name, detail, is_default in items:
            row = Gtk.ListBoxRow()
            row.vid = name
            extra = "   ·  ".join(p for p in (detail, "default" if is_default else "") if p)
            row.title = (f"<b>{GLib.markup_escape_text(name)}</b>" + (
                f"   <span foreground='#a9bbc5'>{GLib.markup_escape_text(extra)}</span>"
                if extra else ""))
            box = Gtk.Box(spacing=10, margin_start=10, margin_end=4, margin_top=4, margin_bottom=4)
            box.pack_start(Gtk.Label(label=name, xalign=0), False, False, 0)
            info = Gtk.Label(label="   ·  ".join(p for p in (detail, "default" if is_default else "")
                                                  if p), xalign=0)
            info.get_style_context().add_class("dim-label")
            box.pack_start(info, True, True, 0)
            x = Gtk.Button.new_from_icon_name("window-close-symbolic", Gtk.IconSize.BUTTON)
            x.get_style_context().add_class("vc-x")
            x.set_focus_on_click(False)
            x.set_tooltip_text(f"Remove the voice '{name}'")
            x.connect("clicked", lambda b, v=name: self._remove(v))
            box.pack_start(x, False, False, 0)
            row.add(box)
            self.list.add(row)
        self.list.show_all()
        self._select(active, emit=False)

    def get_active_id(self):
        return self.active

    def set_active_id(self, name):
        self._select(name, emit=True)

    def _row(self, name):
        return next((r for r in self.list.get_children() if r.vid == name), None)

    def _select(self, name, emit):
        row = self._row(name)
        changed = (row.vid if row else None) != self.active
        self.active = row.vid if row else None
        if row is not None:
            self.list.select_row(row)
        else:
            self.list.unselect_all()
        self.label.set_markup(row.title if row else "No voices yet")
        if emit and changed:
            self.on_changed()

    def _activated(self, listbox, row):
        self.get_popover().popdown()
        self._select(row.vid, emit=True)

    def _remove(self, name):
        self.get_popover().popdown()
        self.on_remove(name)


class ResultRow(Gtk.ListBoxRow):
    def __init__(self, win, path):
        super().__init__()
        self.win, self.path, self.seed = win, path, None
        self.length = duration(path)
        box = Gtk.Box(spacing=10, margin_start=8, margin_end=6, margin_top=6, margin_bottom=6)
        self.play = Gtk.Button.new_from_icon_name("media-playback-start-symbolic",
                                                  Gtk.IconSize.BUTTON)
        self.play.get_style_context().add_class("vc-round")
        self.play.set_valign(Gtk.Align.CENTER)
        self.play.set_tooltip_text("Play")
        self.play.connect("clicked", lambda b: win.toggle_play(self.path))
        box.pack_start(self.play, False, False, 0)
        text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        title = Gtk.Label(label=os.path.basename(path), xalign=0)
        title.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        title.get_style_context().add_class("vc-title")
        self.sub = Gtk.Label(xalign=0)
        self.sub.set_ellipsize(Pango.EllipsizeMode.END)
        self.sub.get_style_context().add_class("vc-sub")
        text.pack_start(title, False, False, 0)
        text.pack_start(self.sub, False, False, 0)
        box.pack_start(text, True, True, 0)
        for icon, tip, cb in (("document-open-folder-symbolic", "Show in folder",
                               lambda b: show_in_folder(self.path)),
                              ("user-trash-symbolic", "Move to trash", lambda b: win.trash(self))):
            b = Gtk.Button.new_from_icon_name(icon, Gtk.IconSize.BUTTON)
            b.set_valign(Gtk.Align.CENTER)
            b.set_tooltip_text(tip)
            b.get_style_context().add_class("vc-flat")
            b.connect("clicked", cb)
            box.pack_start(b, False, False, 0)
        # drag the file out, e.g. into WhatsApp in Ferdium (an EventBox: rows
        # have no input window of their own)
        grip = Gtk.EventBox()
        grip.add(box)
        grip.set_tooltip_text(f"{path}\nDrag it into a chat (WhatsApp, Discord ...) or a folder.")
        grip.drag_source_set(Gdk.ModifierType.BUTTON1_MASK, [], Gdk.DragAction.COPY)
        grip.drag_source_add_uri_targets()
        grip.drag_source_set_icon_name("audio-x-generic")
        grip.connect("drag-data-get", lambda w, ctx, data, info, t:
                     data.set_uris([Gio.File.new_for_path(self.path).get_uri()]))
        self.add(grip)
        self.update()

    def update(self):
        parts = [f"{self.length:.1f} s" if self.length else None,
                 f"seed {self.seed}" if self.seed is not None else None,
                 os.path.dirname(self.path).replace(os.path.expanduser("~"), "~", 1)]
        self.sub.set_text("  ·  ".join(p for p in parts if p))
        player = self.win.player
        current = player.path == self.path
        playing = current and player.playing
        self.play.set_image(Gtk.Image.new_from_icon_name(
            "media-playback-pause-symbolic" if playing else "media-playback-start-symbolic",
            Gtk.IconSize.BUTTON))
        self.play.set_tooltip_text("Pause" if playing else "Resume" if current else "Play")
        ctx = self.get_style_context()
        (ctx.add_class if current else ctx.remove_class)("vc-current")


class PlayerBar(Gtk.Box):
    """Play/pause, a seek line with times and the playback volume, for one
    kind of file: the selected voice's recording, or the results. target()
    is the file it plays (None: nothing); owns(path) says whether the file
    the player has loaded is one of its own (otherwise it shows its target
    at the start)."""

    def __init__(self, win, target, owns, title):
        super().__init__(spacing=10)
        self.win, self.target, self.owns = win, target, owns
        self.lengths: dict[str, float | None] = {}
        self.btn = Gtk.Button.new_from_icon_name("media-playback-start-symbolic",
                                                 Gtk.IconSize.BUTTON)
        self.btn.get_style_context().add_class("vc-round")
        self.btn.get_style_context().add_class("vc-filled")
        self.btn.set_valign(Gtk.Align.CENTER)
        self.btn.connect("clicked", self.toggle)
        self.pack_start(self.btn, False, False, 0)
        self.title = None
        if title:
            self.title = Gtk.Label(label=title, xalign=0, width_chars=16, max_width_chars=30)
            self.title.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
            self.pack_start(self.title, False, False, 0)
        self.empty = title
        self.pos = Gtk.Label(label="0:00")
        self.pos.get_style_context().add_class("vc-time")
        self.pack_start(self.pos, False, False, 0)
        self.scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 1, 0.1)
        self.scale.set_draw_value(False)
        self.scale.get_style_context().add_class("vc-seek")
        self.scale.set_hexpand(True)
        self.scale.set_tooltip_text("Click or drag to jump")
        self.scale.connect("change-value", self.seek)
        self.pack_start(self.scale, True, True, 0)
        self.len = Gtk.Label(label="0:00")
        self.len.get_style_context().add_class("vc-time")
        self.pack_start(self.len, False, False, 0)
        self.vol = Gtk.VolumeButton()
        self.vol.get_style_context().add_class("vc-flat")
        self.vol.set_value(win.player.volume)
        self.vol.set_tooltip_text("Playback volume (the saved files are not changed)")
        self.vol.connect("value-changed", lambda b, v: win.set_volume(v))
        self.pack_start(self.vol, False, False, 0)
        self._timer = None

    def mine(self) -> bool:
        p = self.win.player.path
        return p is not None and self.owns(p)

    def toggle(self, *_):
        if self.mine():
            self.win.player.toggle()
        else:
            t = self.target()
            if t and os.path.isfile(t):
                self.win.player.play([t])

    def seek(self, scale, scroll, value):
        if not self.mine():
            return True  # its file is not loaded: keep the line where it is
        self.win.player.seek(value)
        self.pos.set_text(mmss(min(max(value, 0), scale.get_adjustment().get_upper())))
        return False

    def length(self, path: str) -> float | None:
        try:
            key = f"{path}:{os.path.getmtime(path)}"
        except OSError:
            return None
        if key not in self.lengths:
            self.lengths[key] = (vc.wav_seconds(path) if path.endswith(".wav")
                                 else duration(path))
        return self.lengths[key]

    def update(self) -> bool:
        """Refresh; keeps itself going (5x a second) while its file plays."""
        p = self.win.player
        mine = self.mine()
        shown = p.path if mine else self.target()
        if shown is not None and not mine and not os.path.isfile(shown):
            shown = None
        if self.title is not None:
            self.title.set_text(os.path.basename(shown) if shown else self.empty)
            self.title.set_tooltip_text(shown)
            ctx = self.title.get_style_context()
            (ctx.add_class if shown else ctx.remove_class)("vc-title")
            (ctx.remove_class if shown else ctx.add_class)("vc-hint")
        playing = mine and p.playing
        self.btn.set_sensitive(shown is not None)
        self.btn.set_image(Gtk.Image.new_from_icon_name(
            "media-playback-pause-symbolic" if playing else "media-playback-start-symbolic",
            Gtk.IconSize.BUTTON))
        self.btn.set_tooltip_text("Pause" if playing else "Play")
        self.scale.set_sensitive(mine and p.can_seek)
        pos = p.position() if mine else None
        if pos is not None:
            now, length = pos
        else:
            now, length = 0.0, (self.length(shown) if shown and not mine else None)
        if pos is not None or not mine:
            self.scale.set_range(0, max(length or 0.0, 0.1))
            self.scale.set_value(now)
            self.pos.set_text(mmss(now))
            self.len.set_text(mmss(length) if length else "0:00")
        if playing and self._timer is None:
            self._timer = GLib.timeout_add(200, self._tick)
        return playing

    def _tick(self):
        if self.update():
            return True
        self._timer = None
        return False


class Window(Gtk.ApplicationWindow):
    def __init__(self, app):
        super().__init__(application=app, title="VoiceCloner")
        self.cfg = load_config()
        self.set_default_size(*self.cfg["size"])
        self.set_icon_name("audio-input-microphone")
        self.player = Player(self.player_changed)
        self.player.set_volume(min(max(float(self.cfg["volume"]), 0.0), 1.0))
        self.last_played = None  # the result the results bar shows when nothing plays
        self.job, self.run = None, None
        self._closing = self._enter_down = False
        self.rows: list[ResultRow] = []
        self.quality: dict[str, tuple[float, str]] = {}  # voice -> (seconds, label)

        css = Gtk.CssProvider()
        css.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), css,
                                                 Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.get_style_context().add_class("vc-window")

        main = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, margin=16)
        self.add(main)

        # voice card: voice, language, style, format
        card, body = self._card("VOICE")
        main.pack_start(card, False, False, 0)
        row = Gtk.Box(spacing=8)
        body.pack_start(row, False, False, 0)
        self.voice = VoicePicker(self.voice_changed, self.remove_voice_named)
        self.voice.set_tooltip_text("Saved voice to speak with (× in the list removes one)")
        row.pack_start(self.voice, True, True, 0)
        self.add_btn = Gtk.Button(label="Add voice…")
        self.add_btn.get_style_context().add_class("vc-outline")
        self.add_btn.set_tooltip_text("Save a new voice from a recording or a video")
        self.add_btn.connect("clicked", self.add_voice)
        row.pack_start(self.add_btn, False, False, 0)
        row.pack_start(self._voice_menu(), False, False, 0)
        # the selected voice's recording: play, seek, volume
        self.voice_bar = PlayerBar(self, lambda: self.voice_id() and vc.ref_path(self.voice_id()),
                                   lambda p: p == (self.voice_id() and vc.ref_path(self.voice_id())),
                                   None)
        self.voice_bar.btn.set_tooltip_text("Listen to this voice's recording")
        body.pack_start(self.voice_bar, False, False, 0)

        # which Chatterbox model speaks
        row = Gtk.Box(spacing=8)
        body.pack_start(row, False, False, 0)
        row.pack_start(self._field("Model"), False, False, 0)
        self.model = Gtk.ComboBoxText()
        for mid, name in MODEL_NAMES:
            self.model.append(mid, name)
        self.model.set_active_id(self.cfg["model"] if self.cfg["model"] in vc.MODELS
                                 else "multilingual")
        self.model.set_tooltip_text(
            "Multilingual: 23 languages, the best for Turkish. English: the original "
            "Chatterbox, English only. Turbo: English only and the fastest; it also acts "
            "[laugh], [sigh], [cough] … written in the text, but has no Emotion or Pace "
            "control. Each model is downloaded (~3 GB) the first time it is used.")
        row.pack_start(self.model, False, False, 0)
        self.model_note = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.END)
        self.model_note.get_style_context().add_class("vc-dim")
        row.pack_start(self.model_note, True, True, 0)
        self._lang_before = None  # the multilingual language while an English model is chosen

        row = Gtk.Box(spacing=8)
        body.pack_start(row, False, False, 0)
        row.pack_start(self._field("Language"), False, False, 0)
        self.lang = Gtk.ComboBoxText()
        for code, name in sorted(vc.LANGS.items(), key=lambda kv: kv[1]):
            self.lang.append(code, name)
        self.lang.set_active_id(self.cfg["lang"] if self.cfg["lang"] in vc.LANGS else "tr")
        self.lang.set_tooltip_text("Language of the text. A wrong one reads it with that accent.")
        self.lang.connect("changed", lambda c: self.literal.set_sensitive(c.get_active_id() == "tr"))
        row.pack_start(self.lang, False, False, 0)
        row.pack_start(self._field("Style"), False, False, 10)
        self.style = Gtk.ComboBoxText()
        for sid, name, _ in STYLES:
            self.style.append(sid, name)
        self.style.append("custom", "Custom")
        self.style.set_tooltip_text("How it is read. Natural fits most texts; Angry says every "
                                    "sentence as an exclamation, with strong emphasis (angrier "
                                    "still with an angry recording as the voice). "
                                    "Custom = your own values under Options.")
        row.pack_start(self.style, False, False, 0)
        row.pack_start(self._field("Save as"), False, False, 10)
        self.fmt = Gtk.ComboBoxText()
        for ext, name in FORMATS:
            self.fmt.append(ext, name)
        self.fmt.set_active_id(self.cfg["format"] if self.cfg["format"] in dict(FORMATS) else "ogg")
        self.fmt.set_tooltip_text("File type of the result. OGG and MP3 can be sent in WhatsApp.")
        row.pack_start(self.fmt, False, False, 0)

        # speaking speed of the result (the pitch stays the same)
        row = Gtk.Box(spacing=8)
        row.get_style_context().add_class("vc-options")  # the slider look of Options
        body.pack_start(row, False, False, 0)
        tip = ("How fast it speaks: the result is sped up or slowed down without "
               "changing the voice's pitch. Pauses scale with it. Default 1.0×.")
        lab = self._field("Speed")
        lab.set_tooltip_text(tip)
        row.pack_start(lab, False, False, 0)
        self.speed = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.5, 2.0, 0.05)
        self.speed.set_digits(2)
        self.speed.set_value_pos(Gtk.PositionType.RIGHT)
        self.speed.set_hexpand(True)
        for mark in (0.75, 1.0, 1.25, 1.5):
            self.speed.add_mark(mark, Gtk.PositionType.BOTTOM, None)
        self.speed.set_value(min(max(float(self.cfg["speed"]), 0.5), 2.0))
        self.speed.connect("format-value", lambda s, v: f"{v:.2f}×")
        self.speed.set_tooltip_text(tip)
        row.pack_start(self.speed, True, True, 0)

        # text card
        self.counter = Gtk.Label(xalign=1)
        self.counter.get_style_context().add_class("vc-dim")
        self.text_card, body = self._card("TEXT", self.counter)
        main.pack_start(self.text_card, True, True, 0)
        self.text = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR, left_margin=2, right_margin=2,
                                 top_margin=2, bottom_margin=2, accepts_tab=False)
        scroll = Gtk.ScrolledWindow(vexpand=True)
        scroll.set_min_content_height(130)
        scroll.add(self.text)
        overlay = Gtk.Overlay()
        overlay.add(scroll)
        self.hint = Gtk.Label(label=TEXT_HINT, xalign=0, yalign=0,
                              margin_start=3, margin_top=2)
        self.hint.get_style_context().add_class("vc-hint")
        self.hint.set_halign(Gtk.Align.START)
        self.hint.set_valign(Gtk.Align.START)
        overlay.add_overlay(self.hint)
        overlay.set_overlay_pass_through(self.hint, True)
        self.text.get_buffer().connect("changed", self.text_changed)
        for sig, on in (("focus-in-event", True), ("focus-out-event", False)):
            self.text.connect(sig, lambda w, e, on=on: (self.text_card.get_style_context().add_class
                                                        if on else self.text_card.get_style_context()
                                                        .remove_class)("vc-focus") and False)
        body.pack_start(overlay, True, True, 0)

        main.pack_start(self._options(), False, False, 0)
        self.scales["speed"] = self.speed  # saved and reset with the options
        for key in ("exaggeration", "cfg", "temperature"):
            self.scales[key].connect("value-changed", lambda s: self.sync_style())
        self.style.connect("changed", self.style_changed)
        self.sync_style()
        self.model.connect("changed", self.model_changed)
        self.model_changed()
        if self.cfg["style"] == "custom":  # chosen on purpose, even with a preset's values
            self._syncing = True
            self.style.set_active_id("custom")
            self._syncing = False

        # speak + progress + status
        self.speak = Gtk.Button(label="SPEAK")
        self.speak.set_tooltip_text("Ctrl+Enter")
        self.speak.get_style_context().add_class("vc-speak")
        self.speak.connect("clicked", self.speak_clicked)
        main.pack_start(self.speak, False, False, 0)
        self.progress = Gtk.ProgressBar(show_text=True, no_show_all=True)
        self.progress.get_style_context().add_class("vc-progress")
        self.progress.set_pulse_step(0.08)
        main.pack_start(self.progress, False, False, 0)
        self.status = Gtk.Label(xalign=0, wrap=True, selectable=True, lines=2, margin_start=2)
        self.status.get_style_context().add_class("vc-status")
        self.status.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self.status.set_ellipsize(Pango.EllipsizeMode.END)
        main.pack_start(self.status, False, False, 0)

        # results card: player line, then the files
        self.result_count = Gtk.Label(xalign=1)
        self.result_count.get_style_context().add_class("vc-dim")
        card, body = self._card("RESULTS", self.result_count)
        main.pack_start(card, True, True, 0)
        self.result_bar = PlayerBar(self, lambda: self.last_played,
                                    lambda p: not vc.in_library(p), "Nothing played yet")
        body.pack_start(self.result_bar, False, False, 0)
        sep = Gtk.Box()
        sep.get_style_context().add_class("vc-sep")
        body.pack_start(sep, False, False, 2)
        self.results = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE)
        self.results.get_style_context().add_class("vc-results")
        empty = Gtk.Label(label="Results show up here. Drag one into a chat to send it.",
                          margin=16)
        empty.get_style_context().add_class("vc-hint")
        empty.show()
        self.results.set_placeholder(empty)
        rscroll = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER, vexpand=True)
        rscroll.set_min_content_height(110)
        rscroll.add(self.results)
        body.pack_start(rscroll, True, True, 0)

        # raw output of the command, for when something goes wrong
        self.log = Gtk.TextView(editable=False, cursor_visible=False,
                                wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.log.get_style_context().add_class("vc-log")
        lscroll = Gtk.ScrolledWindow(min_content_height=130)
        lscroll.add(self.log)
        lcard = Gtk.Box()
        lcard.get_style_context().add_class("vc-card")
        lcard.pack_start(lscroll, True, True, 0)
        details = Gtk.Expander(label="Details")
        lcard.set_margin_top(8)
        details.add(lcard)
        main.pack_start(details, False, False, 0)

        self.connect("key-press-event", self.key_pressed)
        self.connect("key-release-event", self.key_released)
        self.connect("delete-event", self.closing)
        self.connect("focus-in-event", lambda w, e: self.reload_voices())
        self.reload_voices(select=self.cfg["voice"])
        self.literal.set_sensitive(self.lang.get_active_id() == "tr")
        self.set_status("Ready." if vc.list_refs() else "No voices yet: click “Add voice…”.")
        self.update_counts()
        self.show_all()
        self.hint.set_visible(True)
        self.text.grab_focus()

    # ------------------------------------------------------------ widgets

    @staticmethod
    def _label(text):
        return Gtk.Label(label=text, xalign=0)

    @classmethod
    def _field(cls, text):
        lab = cls._label(text)
        lab.get_style_context().add_class("vc-field")
        return lab

    @staticmethod
    def _card(title, extra=None):
        """A rounded panel with a small heading -> (panel, body)."""
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        card.get_style_context().add_class("vc-card")
        head = Gtk.Box(spacing=8)
        lab = Gtk.Label(label=title, xalign=0)
        lab.get_style_context().add_class("vc-section")
        head.pack_start(lab, False, False, 0)
        if extra is not None:
            head.pack_end(extra, False, False, 0)
        card.pack_start(head, False, False, 0)
        body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        card.pack_start(body, True, True, 0)
        return card, body

    def text_changed(self, buf):
        self.hint.set_visible(buf.get_char_count() == 0)
        self.update_counts()

    def update_counts(self):
        buf = self.text.get_buffer()
        text = buf.get_text(buf.get_start_iter(), buf.get_end_iter(), False).strip()
        if text:
            n = len(vc.split_text(vc.clean_input(text)))
            self.counter.set_text(f"{len(text)} characters  ·  {n} sentence{'s' * (n != 1)}")
        else:
            self.counter.set_text("")
        k = len(self.rows)
        self.result_count.set_text(f"{k} file{'s' * (k != 1)}" if k else "")

    def _voice_menu(self):
        menu = Gtk.Menu()
        for label, cb in (("Make this the default voice", self.make_default),
                          ("Rename this voice…", self.rename_voice),
                          ("Train this voice…", self.train_voice),
                          ("Remove this voice…", self.remove_voice),
                          ("Open the voices folder", lambda i: show_in_folder(vc.REF_DIR))):
            item = Gtk.MenuItem(label=label)
            item.connect("activate", cb)
            menu.append(item)
        menu.show_all()
        btn = Gtk.MenuButton(popup=menu)
        btn.get_style_context().add_class("vc-flat")
        btn.set_image(Gtk.Image.new_from_icon_name("view-more-symbolic", Gtk.IconSize.BUTTON))
        btn.set_tooltip_text("More voice actions")
        return btn

    def _options(self):
        grid = Gtk.Grid(column_spacing=12, row_spacing=6)
        self.scales, self.scale_labels = {}, {}
        for i, (key, label, lo, hi, step, default, tip) in enumerate(SLIDERS):
            lab = self._field(label)
            lab.set_tooltip_text(tip)
            grid.attach(lab, 0, i, 1, 1)
            self.scale_labels[key] = lab
            s = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, lo, hi, step)
            s.set_digits(2)
            s.set_value_pos(Gtk.PositionType.RIGHT)
            s.set_hexpand(True)
            s.add_mark(default, Gtk.PositionType.BOTTOM, None)
            s.set_value(min(max(float(self.cfg[key]), lo), hi))
            s.set_tooltip_text(tip + f" Default {default:g}.")
            grid.attach(s, 1, i, 3, 1)
            self.scales[key] = s
        i = len(SLIDERS)
        grid.attach(self._field("Takes"), 0, i, 1, 1)
        self.takes = Gtk.ComboBoxText(halign=Gtk.Align.START)
        for k in range(1, 11):
            self.takes.append(str(k), f"{k} take{'s' * (k != 1)}")
        self.takes.set_active_id(str(min(max(int(self.cfg["takes"]), 1), 10)))
        self.takes.set_tooltip_text("Make several versions to pick the best one by ear.")
        grid.attach(self.takes, 1, i, 1, 1)
        seed_lab = self._field("Seed")
        seed_lab.set_halign(Gtk.Align.END)
        grid.attach(seed_lab, 2, i, 1, 1)
        self.seed = Gtk.Entry(placeholder_text="random", width_chars=10, input_purpose=Gtk.InputPurpose.DIGITS)
        self.seed.set_tooltip_text("Same seed + same text + same settings = the same audio again. "
                                   "Every result shows its seed.")
        grid.attach(self.seed, 3, i, 1, 1)
        i += 1
        grid.attach(self._field("Save to"), 0, i, 1, 1)
        self.folder = Gtk.FileChooserButton(title="Save results to",
                                            action=Gtk.FileChooserAction.SELECT_FOLDER)
        folder = self.cfg["folder"] if os.path.isdir(self.cfg["folder"]) else os.path.expanduser("~")
        self.folder.set_filename(folder)
        grid.attach(self.folder, 1, i, 3, 1)
        i += 1
        self.play_done = Gtk.CheckButton(label="Play when done")
        self.play_done.set_active(bool(self.cfg["play"]))
        grid.attach(self.play_done, 0, i, 4, 1)
        self.literal = Gtk.CheckButton(label="Read the text exactly as written")
        self.literal.set_tooltip_text("Turkish only: no reading of numbers, dates, % or "
                                      "abbreviations (15 → on beş, Dr. → Doktor).")
        self.literal.set_active(bool(self.cfg["literal"]))
        grid.attach(self.literal, 0, i + 1, 4, 1)
        self.raw = Gtk.CheckButton(label="No clean-up (raw model output)")
        self.raw.set_tooltip_text("Keep the model output as is: no tail cutting, pause fixing, "
                                  "volume matching or retries.")
        self.raw.set_active(bool(self.cfg["raw"]))
        grid.attach(self.raw, 0, i + 2, 4, 1)
        reset = Gtk.Button(label="Reset options", halign=Gtk.Align.START, margin_top=4)
        reset.get_style_context().add_class("vc-outline")
        reset.connect("clicked", self.reset_options)
        grid.attach(reset, 0, i + 3, 4, 1)
        card = Gtk.Box(margin_top=8)
        card.get_style_context().add_class("vc-card")
        card.get_style_context().add_class("vc-options")
        card.pack_start(grid, True, True, 0)
        exp = Gtk.Expander(label="Options")
        exp.add(card)
        self.options_exp = exp
        return exp

    def model_changed(self, *_):
        """English-only models fix the language; Turbo ignores Emotion and Pace."""
        mid = self.model.get_active_id() or "multilingual"
        english = mid in vc.ENGLISH_ONLY
        if english:
            if self._lang_before is None:
                self._lang_before = self.lang.get_active_id()
            self.lang.set_active_id("en")
        elif self._lang_before is not None:
            self.lang.set_active_id(self._lang_before)
            self._lang_before = None
        self.lang.set_sensitive(not english)
        self.lang.set_tooltip_text("This model reads English only." if english else
                                   "Language of the text. A wrong one reads it with that accent.")
        for key in ("exaggeration", "cfg"):  # Turbo has no emotion or pacing control
            self.scales[key].set_sensitive(mid != "turbo")
            self.scale_labels[key].set_sensitive(mid != "turbo")
        note = {"multilingual": "23 languages", "v3": "23 languages · newer", "english": "English only",
                "turbo": "English only · fastest"}[mid]
        if not vc.model_cached(mid):
            note += " · downloads 3 GB once"
        self.model_note.set_text(note)
        self.model_note.set_tooltip_text(note)
        self.hint.set_text(TEXT_HINT + ("  [laugh] [sigh] [cough] … are acted." if mid == "turbo"
                                        else ""))

    def sync_style(self):
        """Show the preset that matches the sliders, or Custom."""
        values = {k: round(self.scales[k].get_value(), 2) for k in ("exaggeration", "cfg", "temperature")}
        sid = next((sid for sid, _, v in STYLES if v == values), "custom")
        if self.style.get_active_id() != sid:
            self._syncing = True
            self.style.set_active_id(sid)
            self._syncing = False

    def style_changed(self, combo):
        if getattr(self, "_syncing", False):
            return
        sid = combo.get_active_id()
        preset = next((v for s, _, v in STYLES if s == sid), None)
        if preset is None:  # Custom: the sliders are under Options
            self.options_exp.set_expanded(True)
            return
        for key, value in preset.items():
            self.scales[key].set_value(value)

    def reset_options(self, *_):
        for key, s in self.scales.items():
            s.set_value(DEFAULTS[key])
        self.sync_style()
        self.takes.set_active_id(str(DEFAULTS["takes"]))
        self.seed.set_text("")
        self.literal.set_active(False)
        self.raw.set_active(False)
        self.play_done.set_active(True)

    # ------------------------------------------------------------ voices

    def voice_id(self):
        return self.voice.get_active_id()

    def reload_voices(self, select=None):
        refs, default = vc.list_refs(), vc.get_default()
        state = (tuple(refs), default)
        if getattr(self, "_voices", None) == state and select is None:
            return
        self._voices = state
        keep = select or self.voice_id() or default
        items = []
        for r in refs:
            info = self.quality.get(r)
            items.append((r, f"{info[0]:.1f} s, {info[1]}" if info else "", r == default))
        self.voice.set_items(items, keep if keep in refs else default)
        self.voice_changed()
        if any(r not in self.quality for r in refs):
            self.load_quality()

    def load_quality(self):
        """Length and quality of every voice, from 'voice-clone list' (about 1 s)."""
        if getattr(self, "_quality_job", None) is not None:
            return
        found, measured = {}, set(vc.list_refs())

        def line(text):
            m = re.match(r"(\S+)\s+([\d.]+) s\s+(.*?)(?:\s+\(default\))?$", text)
            if m:
                found[m.group(1)] = (float(m.group(2)), m.group(3).strip())

        def done(code):
            self._quality_job = None
            if set(vc.list_refs()) != measured:  # changed meanwhile: measure again
                self.load_quality()
                return
            for name in vc.list_refs():  # no endless retries for an unreadable file
                found.setdefault(name, (vc.wav_seconds(vc.ref_path(name)), "unknown"))
            self.quality = found
            self.reload_voices(select=self.voice_id())

        try:
            self._quality_job = Job([CLI, "list"], on_out=line, on_done=done)
        except GLib.Error:
            self._quality_job = None

    def voice_changed(self, *_):
        name = self.voice_id()
        p = self.player.path
        if p is not None and vc.in_library(p) and p != (name and vc.ref_path(name)):
            self.player.stop()  # another voice's recording: the bar follows the selection
        self.player_changed()
        if self.job is not None:
            return
        info = self.quality.get(name) if name else None
        if info and any(w in info[1] for w in WEAK):
            self.set_status(f"'{name}' is {info[1]}: the result may copy that. "
                            "A clean recording of 10+ seconds works best.", kind="warn")
        elif self.status.get_text().startswith("'") or not self.status.get_text():
            self.set_status("Ready.")

    def busy_with_voices(self) -> bool:
        if self.job is None:
            return False
        self.message("Wait until it finishes",
                     "Saved voices can be changed again when it is done (or stopped).")
        return True

    def rename_voice(self, *_):
        old = self.voice_id()
        if not old or self.busy_with_voices():
            return
        d = Gtk.Dialog(title="Rename the voice", transient_for=self, modal=True)
        d.add_button("Cancel", Gtk.ResponseType.CANCEL)
        d.add_button("Rename", Gtk.ResponseType.OK).get_style_context().add_class("suggested-action")
        d.set_default_response(Gtk.ResponseType.OK)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin=14)
        box.pack_start(self._label(f"New name for '{old}':"), False, False, 0)
        entry = Gtk.Entry(text=old, activates_default=True, width_chars=36)
        box.pack_start(entry, False, False, 0)
        d.get_content_area().add(box)
        d.show_all()
        while True:
            if d.run() != Gtk.ResponseType.OK:
                d.destroy()
                return
            typed = entry.get_text().strip()
            new = vc.slugify(typed)
            if new == "voice" and "voice" not in typed.lower():
                self.message("Use Latin letters or digits in the name.", parent=d)
                continue
            force = new != old and os.path.exists(vc.ref_path(new))
            if force and not self.ask(f"Replace the voice '{new}'?",
                                      "A voice with this name already exists.", "Replace",
                                      destructive=True, parent=d):
                continue
            break
        d.destroy()
        if new == old:
            return
        if self.player.path == vc.ref_path(old):
            self.player.stop()
        r = subprocess.run([CLI, "rename", old, new] + (["-f"] if force else []),
                           capture_output=True, text=True)
        if r.returncode == 0 and old in self.quality:
            self.quality[new] = self.quality.pop(old)
        self.reload_voices(select=new if r.returncode == 0 else old)
        self.set_status((r.stdout or r.stderr).strip().removeprefix("voice-clone: "),
                        error=r.returncode != 0)

    def make_default(self, *_):
        name = self.voice_id()
        if name:
            vc.set_default(name)
            self.reload_voices(select=name)
            self.set_status(f"Default voice is now '{name}'.")

    def remove_voice(self, *_):
        self.remove_voice_named(self.voice_id())

    def remove_voice_named(self, name):
        if not name or self.busy_with_voices():
            return
        if not self.ask(f"Remove the voice '{name}'?",
                        "Its saved 10-second clip is deleted. The original recording is not touched.",
                        "Remove", destructive=True):
            return
        if self.player.path == vc.ref_path(name):
            self.player.stop()
        r = subprocess.run([CLI, "remove", name], capture_output=True, text=True)
        self.quality.pop(name, None)
        if self.last_played == vc.ref_path(name):
            self.last_played = None
        keep = self.voice_id()
        self.reload_voices(select=keep if keep != name else vc.get_default())
        self.set_status((r.stdout or r.stderr).strip().replace("\n", " "), error=r.returncode != 0)

    def add_voice(self, *_):
        d = Gtk.Dialog(title="Add a voice", transient_for=self, modal=True)
        d.add_button("Cancel", Gtk.ResponseType.CANCEL)
        ok = d.add_button("Add", Gtk.ResponseType.OK)
        ok.get_style_context().add_class("suggested-action")
        ok.set_sensitive(False)
        d.set_default_response(Gtk.ResponseType.OK)
        grid = Gtk.Grid(column_spacing=10, row_spacing=8, margin=14)
        d.get_content_area().add(grid)
        grid.attach(self._label("Recording"), 0, 0, 1, 1)
        chooser = Gtk.FileChooserButton(title="Choose a recording or a video",
                                        action=Gtk.FileChooserAction.OPEN, hexpand=True)
        filt = Gtk.FileFilter()
        filt.set_name("Audio and video")
        filt.add_mime_type("audio/*")
        filt.add_mime_type("video/*")
        chooser.add_filter(filt)
        anyf = Gtk.FileFilter()
        anyf.set_name("All files")
        anyf.add_pattern("*")
        chooser.add_filter(anyf)
        if os.path.isdir(os.path.expanduser("~/Downloads")):
            chooser.set_current_folder(os.path.expanduser("~/Downloads"))
        grid.attach(chooser, 1, 0, 1, 1)
        grid.attach(self._label("Name"), 0, 1, 1, 1)
        name = Gtk.Entry(activates_default=True, placeholder_text="from the file name")
        grid.attach(name, 1, 1, 1, 1)
        grid.attach(self._label("Start at"), 0, 2, 1, 1)
        start = Gtk.Entry(activates_default=True, placeholder_text="automatic (or seconds, or m:ss)")
        start.set_tooltip_text("Leave empty: the cleanest 10 s of speech is picked for you.")
        grid.attach(start, 1, 2, 1, 1)
        default = Gtk.CheckButton(label="Make it the default voice")
        default.set_active(not vc.list_refs())
        grid.attach(default, 1, 3, 1, 1)
        note = Gtk.Label(xalign=0, wrap=True, max_width_chars=52, label=(
            "Best: 10+ seconds of one person talking, without music, echo or noise. "
            "Only use your own voice or one you have permission to use."))
        note.get_style_context().add_class("dim-label")
        grid.attach(note, 0, 4, 2, 1)

        def file_set(c):
            path = c.get_filename()
            ok.set_sensitive(bool(path))
            if path:
                name.set_placeholder_text(vc.slugify(os.path.splitext(os.path.basename(path))[0]))

        chooser.connect("file-set", file_set)
        d.show_all()
        while True:
            if d.run() != Gtk.ResponseType.OK:
                d.destroy()
                return
            path = chooser.get_filename()
            sec = start.get_text().strip()
            if sec:
                m = re.fullmatch(r"(?:(\d+):)?(\d+(?:[.,]\d+)?)", sec)
                if not m:
                    self.message("“Start at” must be seconds (42) or m:ss (1:35).", parent=d)
                    continue
                sec = str(int(m.group(1) or 0) * 60 + float(m.group(2).replace(",", ".")))
            typed = name.get_text().strip()
            nm = vc.slugify(typed or os.path.splitext(os.path.basename(path))[0])
            if typed and nm == "voice" and "voice" not in typed.lower():
                self.message("Use Latin letters or digits in the name.", parent=d)
                continue
            force = os.path.exists(vc.ref_path(nm))
            if force and not self.ask(f"Replace the voice '{nm}'?",
                                      "A voice with this name already exists.", "Replace",
                                      destructive=True, parent=d):
                continue
            break
        d.destroy()
        if self.player.path == vc.ref_path(nm):
            self.player.stop()  # its file is about to be rewritten
        args = [CLI, "add", path, nm] + (["-s", sec] if sec else []) \
            + (["-d"] if default.get_active() else []) + (["-f"] if force else [])
        out, err = [], []

        def done(code):
            self.finish_job()
            if code == 0:
                self.quality.pop(nm, None)  # measured again by load_quality
                self.reload_voices(select=nm)
                lines = [ln for ln in out if not ln.startswith("Try it:")]
                self.set_status(f"Voice '{nm}' added.", kind="ok")
                self.message(f"Voice '{nm}' added", "\n".join(lines))
            else:
                msg = next((ln for ln in reversed(err) if ln.startswith("voice-clone:")),
                           err[-1] if err else f"exit code {code}")
                self.set_status(msg.removeprefix("voice-clone: "), error=True)
                self.message("Could not add the voice", msg.removeprefix("voice-clone: "),
                             error=True)

        self.start_job(args, None, out.append, err.append, done, f"Adding the voice '{nm}'…")

    def train_voice(self, *_):
        """'voice-clone train': learn the selected voice from a longer recording."""
        nm = self.voice_id()
        if not nm or self.busy_with_voices():
            return
        d = Gtk.Dialog(title=f"Train the voice '{nm}'", transient_for=self, modal=True)
        d.add_button("Cancel", Gtk.ResponseType.CANCEL)
        ok = d.add_button("Train", Gtk.ResponseType.OK)
        ok.get_style_context().add_class("suggested-action")
        ok.set_sensitive(False)
        grid = Gtk.Grid(column_spacing=10, row_spacing=8, margin=14)
        d.get_content_area().add(grid)
        grid.attach(self._label("Recording"), 0, 0, 1, 1)
        chooser = Gtk.FileChooserButton(title="Choose a longer recording of this voice",
                                        action=Gtk.FileChooserAction.OPEN, hexpand=True)
        filt = Gtk.FileFilter()
        filt.set_name("Audio and video")
        filt.add_mime_type("audio/*")
        filt.add_mime_type("video/*")
        chooser.add_filter(filt)
        if os.path.isdir(os.path.expanduser("~/Downloads")):
            chooser.set_current_folder(os.path.expanduser("~/Downloads"))
        chooser.connect("file-set", lambda c: ok.set_sensitive(bool(c.get_filename())))
        grid.attach(chooser, 1, 0, 1, 1)
        grid.attach(self._label("Minutes"), 0, 1, 1, 1)
        minutes = Gtk.SpinButton.new_with_range(1, 60, 1)
        minutes.set_value(5)
        minutes.set_tooltip_text("Training time. It stops earlier when it stops getting better.")
        grid.attach(minutes, 1, 1, 1, 1)
        note = Gtk.Label(xalign=0, wrap=True, max_width_chars=52, label=(
            "2-10 minutes of the same person talking. The voice then sounds closer "
            "and less metallic. Other voices and music in the recording are left out."))
        note.get_style_context().add_class("dim-label")
        grid.attach(note, 0, 2, 2, 1)
        d.show_all()
        if d.run() != Gtk.ResponseType.OK:
            d.destroy()
            return
        path, mins = chooser.get_filename(), int(minutes.get_value())
        d.destroy()
        out, err = [], []

        def progress(line):
            err.append(line)
            self.log_line(line)
            if line.startswith("  "):
                self.set_status(f"Training '{nm}': {line.strip()}")

        def done(code):
            self.finish_job()
            if code == 0:
                self.quality.pop(nm, None)
                self.load_quality()
                gain = next((ln.strip() for ln in reversed(err) if "held-out loss" in ln
                             and "->" in ln), "")
                self.set_status(f"Voice '{nm}' trained.", kind="ok")
                self.message(f"Voice '{nm}' trained",
                             "\n".join([ln for ln in out if not ln.startswith("Try it:")]
                                       + ([gain] if gain else [])))
            else:
                msg = next((ln for ln in reversed(err) if ln.startswith("voice-clone:")),
                           err[-1] if err else f"exit code {code}")
                self.set_status(msg.removeprefix("voice-clone: "), error=True)
                self.message("Could not train the voice", msg.removeprefix("voice-clone: "),
                             error=True)

        self.start_job([CLI, "train", nm, path, "-m", str(mins)], None, out.append, progress,
                       done, f"Training '{nm}' (up to {mins} min)…")

    # ------------------------------------------------------------ speaking

    def out_path(self, folder, text, ext, takes):
        words = " ".join(re.findall(r"\w+", re.sub(r"\[[^\]]*\]", " ", text))[:6])  # no [laugh]
        stem = vc.slugify(words)[:48].strip("-")
        if stem == "voice" and "voice" not in words.lower():  # e.g. Russian or Chinese text
            stem = "clone"
        n = 1
        while True:
            base = os.path.join(folder, stem if n == 1 else f"{stem}_{n}")
            outs = [base + ext] if takes == 1 else [f"{base}_take{k}{ext}" for k in range(1, takes + 1)]
            if not any(os.path.exists(p) for p in outs):
                return base + ext
            n += 1

    def speak_clicked(self, *_):
        if self.job is not None:
            r = self.run
            if r is None:  # only speaking can be stopped
                return
            now = time.time()
            if now - r["t0"] < 1.0:  # a double click, not a stop
                return
            if self.job.stopping:
                if r.get("force"):  # FORCE STOP is shown: kill
                    self.job.stop()
                return  # still saving: give it a moment
            self.stop_speaking()
            return
        buf = self.text.get_buffer()
        text = buf.get_text(buf.get_start_iter(), buf.get_end_iter(), False).strip()
        voice = self.voice_id()
        if not voice:
            self.set_status("Add a voice first: click “Add voice…”.", error=True)
            return
        if not text:
            self.set_status("Type some text first.", error=True)
            self.text.grab_focus()
            return
        seed = self.seed.get_text().strip()
        if seed and not seed.isdigit():
            self.set_status("Seed must be a whole number (or empty for random).", error=True)
            return
        folder = self.folder.get_filename() or os.path.expanduser("~/Downloads")
        if not os.access(folder, os.W_OK):
            self.set_status(f"Cannot write to {folder}.", error=True)
            return
        self.save_settings()
        takes = int(self.takes.get_active_id())
        out = self.out_path(folder, text, "." + self.fmt.get_active_id(), takes)
        model = self.model.get_active_id() or "multilingual"
        if model == "turbo" and 0 < vc.wav_seconds(vc.ref_path(voice)) < vc.TURBO_MIN_REF:
            self.set_status("Turbo needs a voice longer than 5 s; pick another voice or "
                            "another model.", error=True)
            return
        args = [CLI, "say", "-r", vc.ref_path(voice), "-m", model,
                "-l", self.lang.get_active_id(), "-o", out, "-n", str(takes)]
        for key, flag in (("exaggeration", "-e"), ("cfg", "-c"), ("temperature", "-t"),
                          ("pause", "--pause"), ("speed", "--speed"), ("breath", "--breath")):
            args += [flag, f"{self.scales[key].get_value():.2f}"]
        if seed:
            args += ["--seed", seed]
        if self.literal.get_active() and self.lang.get_active_id() == "tr":
            args.append("--literal")
        if self.raw.get_active():
            args.append("--raw")
        if self.style.get_active_id() == "angry":
            args.append("--exclaim")
        args.append("-")  # the text comes on stdin
        self.player.stop()
        self.run = {"take": 1, "takes": takes, "n": 0, "done": 0, "t0": time.time(),
                    "loaded": None, "sentence_times": [], "t_sentence": None, "stop_at": None,
                    "saved": [], "seed": None, "error": None, "note": None, "current": ""}
        self.speak.set_label("STOP")
        self.speak.get_style_context().add_class("vc-running")
        self.start_job(args, text, self.say_out, self.say_err, self.say_done, "Loading the model…")

    def say_out(self, line):
        path = line if os.path.isfile(line) else line.strip()
        if path and os.path.isfile(path):
            row = ResultRow(self, path)
            r = self.run
            take = re.search(r"_take(\d+)\.\w+$", path)  # the take's own seed, whatever
            row.seed = (r["seed0"] + int(take.group(1)) - 1  # order the two pipes arrive in
                        if take and r.get("seed0") is not None else r["seed"])
            row.update()
            row.show_all()
            self.results.prepend(row)
            self.rows.append(row)
            self.update_counts()
            self.run["saved"].append(path)

    def say_err(self, line):
        self.log_line(line)
        r = self.run
        m = re.match(r"\[(\d+)/(\d+)\] (.*)", line)
        if m:
            i, r["n"] = int(m.group(1)), int(m.group(2))
            r["done"], r["current"] = i - 1, m.group(3)
            r["t_sentence"], r["note"] = time.time(), None
        elif re.match(r"\s+\d+ s\b", line):  # "      14 s, removed 0.3 s of noise at the end"
            r["done"] += 1
            if r["t_sentence"]:
                r["sentence_times"].append(time.time() - r["t_sentence"])
        elif m := re.match(r"--- take (\d+)/(\d+) \(seed (\d+)\)", line):
            r["take"], r["seed"] = int(m.group(1)), int(m.group(3))
            r["seed0"] = r["seed"] - (r["take"] - 1)
            r["done"] = 0
        elif m := re.match(r"seed (\d+) \(", line):
            r["seed"] = int(m.group(1))
            for row in self.rows:
                if row.path in r["saved"] and row.seed is None:
                    row.seed = r["seed"]
                    row.update()
        elif line.startswith("model loaded"):
            r["loaded"] = time.time()
        elif m := re.match(r"first run: downloading the (\w+) model", line):
            r["note"] = f"Downloading the {m.group(1).capitalize()} model (~3 GB, only once)…"
        elif line.startswith("voice-clone:"):
            r["error"] = line.removeprefix("voice-clone: ")
        elif line.startswith(("note:", "left out characters")):
            r["note"] = line.removeprefix("note: ")
        elif "trying again" in line:
            r["note"] = "A sentence came out wrong; making it again…"
        self.tick()

    def tick(self):
        """Progress bar + status line, once a second and on every output line."""
        r = self.run
        if r is None:
            return False
        elapsed = time.time() - r["t0"]
        if r["stop_at"] is not None:
            self.progress.set_text(f"Stopping…  {mmss(elapsed)}")
            self.set_status("Stopping; saving the finished sentences…")
            if time.time() - r["stop_at"] >= 3.0 and not r.get("force"):
                r["force"] = True
                self.speak.set_label("FORCE STOP")
            return True
        if r["loaded"] is None:
            self.progress.pulse()
            self.progress.set_text(f"Loading the model…  {mmss(elapsed)}")
            if r["note"]:
                self.set_status(r["note"])
            return True
        n, takes, take = max(r["n"], 1), r["takes"], r["take"]
        frac = ((take - 1) + r["done"] / n) / takes
        self.progress.set_fraction(min(frac, 1.0))
        where = f"Sentence {min(r['done'] + 1, n)} of {n}"
        if takes > 1:
            where = f"Take {take} of {takes}  ·  " + where.lower()
        times = r["sentence_times"]
        left = ""
        if times:
            remaining = (n - r["done"]) + (takes - take) * n
            left = f"  ·  about {mmss(remaining * sum(times) / len(times))} left"
        self.progress.set_text(f"{where}  ·  {mmss(elapsed)}{left}")
        self.set_status(r["note"] or f"“{r['current']}”")
        return True

    def say_done(self, code):
        r, self.run = self.run, None
        stopped = r["stop_at"] is not None
        self.finish_job()
        if self._closing:  # the window was closed while speaking: now it can go
            self.get_application().release()
            self.destroy()
            return
        self.model_changed()  # a first run may have downloaded the model
        saved = [p for p in r["saved"] if os.path.isfile(p)]  # (one may be in the trash)
        took = mmss(time.time() - r["t0"])
        names = ", ".join(os.path.basename(p) for p in saved)
        if r.get("force") and code != 0:  # killed: what it was saving is lost
            self.set_status("Force-stopped; nothing more was saved."
                            + (f" Saved before that: {names}" if saved else ""), kind="warn")
        elif code == 0 and saved:
            self.set_status(f"Done in {took}." + (" Drag a result into a chat to send it."
                                                  if len(self.rows) == len(saved) else ""),
                            kind="ok")
            if self.play_done.get_active():
                self.player.play(saved)
        elif stopped:
            self.set_status(f"Stopped; the finished sentences were saved: {names}" if saved
                            else "Stopped; nothing was finished yet.")
        else:
            why = r["error"] or f"voice-clone failed (exit code {code}); open Details below"
            self.set_status(why + (f". Saved before that: {names}" if saved else ""), error=True)

    # ------------------------------------------------------------ jobs

    def start_job(self, args, stdin_text, on_out, on_err, on_done, status):
        self.log_line("$ " + " ".join(GLib.shell_quote(a) for a in args))
        try:
            self.job = Job(args, stdin_text, on_out, on_err, on_done)
        except GLib.Error as e:
            self.set_status(f"Could not start voice-clone: {e.message}", error=True)
            self.run = None
            self.reset_speak()
            return
        self.add_btn.set_sensitive(False)
        if self.run is None:
            self.speak.set_sensitive(False)
        self.progress.set_fraction(0)
        self.progress.set_text(status)
        self.progress.show()
        self.set_status(status)
        self._timer = GLib.timeout_add(150, self._pulse) if self.run is None else \
            GLib.timeout_add(1000, self.tick)
        if self.run is not None:
            GLib.timeout_add(120, self._pulse_loading)

    def _pulse(self):
        if self.job is None:
            return False
        self.progress.pulse()
        return True

    def stop_speaking(self):
        """Ctrl+C for the CLI: it saves the finished sentences, then exits.
        FORCE STOP (kill) is offered after 3 s."""
        r = self.run
        r["stop_at"] = time.time()
        self.job.stop()
        self.speak.set_label("STOPPING…")
        GLib.timeout_add(120, self._pulse_stopping)
        GLib.timeout_add(3050, lambda: self.run is r and self.tick() and False)
        self.tick()

    def _pulse_stopping(self):
        if self.run is None or self.run["stop_at"] is None:
            return False
        self.progress.pulse()
        return True

    def _pulse_loading(self):
        if self.run is None or self.run["loaded"] is not None:
            return False
        self.progress.pulse()
        return True

    def finish_job(self):
        self.job = None
        if getattr(self, "_timer", None):
            GLib.source_remove(self._timer)
            self._timer = None
        self.progress.hide()
        self.add_btn.set_sensitive(True)
        self.reset_speak()

    def reset_speak(self):
        self.speak.set_sensitive(True)
        self.speak.set_label("SPEAK")
        self.speak.get_style_context().remove_class("vc-running")

    # ------------------------------------------------------------ results / playback

    def toggle_play(self, path):
        if self.player.path == path:
            self.player.toggle()
        elif os.path.isfile(path):
            self.player.play([path])

    def player_changed(self):
        p = self.player.path
        if p is not None and not vc.in_library(p):
            self.last_played = p
        for row in self.rows:
            row.update()
        for bar in ("voice_bar", "result_bar"):
            if hasattr(self, bar):
                getattr(self, bar).update()

    def set_volume(self, v):
        """One playback volume for both bars."""
        self.player.set_volume(v)
        for bar in (self.voice_bar, self.result_bar):
            if abs(bar.vol.get_value() - v) > 1e-6:
                bar.vol.set_value(v)

    def trash(self, row):
        if self.player.path == row.path:
            self.player.stop()
        if row.path in self.player.queue:
            self.player.queue.remove(row.path)
        try:
            Gio.File.new_for_path(row.path).trash(None)
        except GLib.Error as e:
            if os.path.exists(row.path):
                self.set_status(f"Could not move it to the trash: {e.message}", error=True)
                return
        if self.last_played == row.path:
            self.last_played = None
            self.player_changed()
        self.rows.remove(row)
        self.results.remove(row)
        self.update_counts()
        self.set_status(f"Moved {os.path.basename(row.path)} to the trash.")

    # ------------------------------------------------------------ misc

    def set_status(self, text, error=False, kind=None):
        """kind: None (plain), "ok", "warn" or "error"."""
        self.status.set_text(text)
        kind = "error" if error else kind
        ctx = self.status.get_style_context()
        for k in ("ok", "warn", "error"):
            (ctx.add_class if k == kind else ctx.remove_class)("vc-" + k)

    def log_line(self, line):
        buf = self.log.get_buffer()
        if not hasattr(self, "_log_end"):
            self._log_end = buf.create_mark(None, buf.get_end_iter(), False)
        buf.insert(buf.get_end_iter(), line + "\n")
        self.log.scroll_to_mark(self._log_end, 0, False, 0, 1)

    def ask(self, title, text, action, destructive=False, parent=None):
        d = Gtk.MessageDialog(transient_for=parent or self, modal=True,
                              message_type=Gtk.MessageType.QUESTION, text=title, secondary_text=text)
        d.add_button("Cancel", Gtk.ResponseType.CANCEL)
        b = d.add_button(action, Gtk.ResponseType.OK)
        if not destructive:  # a plain button for deleting: red is kept for errors
            b.get_style_context().add_class("suggested-action")
        ok = d.run() == Gtk.ResponseType.OK
        d.destroy()
        return ok

    def message(self, title, text=None, error=False, parent=None):
        d = Gtk.MessageDialog(transient_for=parent or self, modal=True,
                              message_type=Gtk.MessageType.ERROR if error else Gtk.MessageType.INFO,
                              buttons=Gtk.ButtonsType.OK, text=title, secondary_text=text)
        d.run()
        d.destroy()

    def key_pressed(self, w, ev):
        if ev.state & Gdk.ModifierType.CONTROL_MASK and ev.keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter):
            if not self._enter_down:  # a held key repeats: only the first press counts
                self._enter_down = True
                self.speak_clicked()
            return True
        return False

    def key_released(self, w, ev):
        if ev.keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter):
            self._enter_down = False
        return False

    def save_settings(self):
        c = self.cfg
        c["voice"] = self.voice_id()
        c["lang"] = self._lang_before or self.lang.get_active_id()  # the multilingual one
        c["model"] = self.model.get_active_id() or "multilingual"
        c["format"] = self.fmt.get_active_id()
        c["folder"] = self.folder.get_filename() or c["folder"]
        for key, s in self.scales.items():
            c[key] = round(s.get_value(), 2)
        c["takes"] = int(self.takes.get_active_id())
        c["literal"] = self.literal.get_active()
        c["raw"] = self.raw.get_active()
        c["play"] = self.play_done.get_active()
        c["style"] = self.style.get_active_id() or ""
        c["volume"] = round(self.player.volume, 2)
        if not (self.get_window() and self.get_window().get_state() & Gdk.WindowState.MAXIMIZED):
            c["size"] = list(self.get_size())
        save_config(c)

    def closing(self, *_):
        if self._closing:
            return True
        if self.run is not None and self.job is not None:
            if not self.ask("Stop speaking and close?",
                            "The sentences finished so far are still saved.", "Stop and close",
                            destructive=True):
                return True
        self.save_settings()
        self.player.stop()
        if self.run is None or self.job is None:  # (it may have finished meanwhile)
            return False
        # Ctrl+C: it saves what is finished and exits; the window goes once it has
        # (say_done), so the job's output still has a reader.
        self._closing = True
        if self.run["stop_at"] is None:
            self.stop_speaking()
        self.get_application().hold()
        self.hide()

        def hung():
            if self._closing and self.job is not None:
                self.job.stop()  # second call: kill
            return False
        GLib.timeout_add_seconds(60, hung)
        return True


class App(Gtk.Application):
    def __init__(self):
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.FLAGS_NONE)
        self.win = None

    def do_activate(self):
        if self.win is None:
            self.win = Window(self)
        elif self.win._closing:  # opened again while it waited to close: stay open
            self.win._closing = False
            self.release()
        self.win.present()


def main() -> int:
    GLib.set_application_name("VoiceCloner")
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    return App().run(sys.argv)


if __name__ == "__main__":
    sys.exit(main())
