#!/bin/sh
# Install voice-clone for the current user: a Python environment in ./venv
# (CPU-only PyTorch), the 'voice-clone' command in ~/.local/bin and bash
# tab completion. Run it again to repair or update. No root needed.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-python3}

command -v ffmpeg >/dev/null 2>&1 || {
    echo "ffmpeg is needed (Debian/Ubuntu: sudo apt install ffmpeg)" >&2; exit 1; }
command -v "$py" >/dev/null 2>&1 || {
    echo "Python 3 is needed (Debian/Ubuntu: sudo apt install python3)" >&2; exit 1; }
"$py" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))' || {
    echo "Python 3.10-3.13 is needed (found $("$py" -V 2>&1)); set PYTHON=python3.x" >&2; exit 1; }

if [ ! -x "$here/venv/bin/python" ]; then
    echo "creating the Python environment in $here/venv"
    "$py" -m venv "$here/venv" || {
        echo "the venv module is missing (Debian/Ubuntu: sudo apt install python3-venv)" >&2
        exit 1; }
fi
"$here/venv/bin/python" -m pip install --upgrade pip
"$here/venv/bin/python" -m pip install -r "$here/requirements.txt"

chmod +x "$here/voice-clone" "$here/VoiceCloner"
mkdir -p "$HOME/.local/bin" "$HOME/.local/share/bash-completion/completions" \
    "$HOME/.local/share/applications"
ln -sf "$here/voice-clone" "$HOME/.local/bin/voice-clone"
ln -sf "$here/VoiceCloner" "$HOME/.local/bin/VoiceCloner"
sed "s|^Exec=.*|Exec=\"$HOME/.local/bin/VoiceCloner\"|" "$here/VoiceCloner.desktop" \
    > "$HOME/.local/share/applications/VoiceCloner.desktop"
ln -sf "$here/completions/voice-clone.bash" \
    "$HOME/.local/share/bash-completion/completions/voice-clone"

echo
echo "Installed. Open a new terminal for tab completion, then:"
echo "  voice-clone add ~/path/to/recording.mp3 myvoice"
echo "  voice-clone -p \"Merhaba, nasılsın?\""
echo "The first run downloads the model (~3 GB) once."
echo "Or open the window: VoiceCloner (also in the application menu)."
python3 -c 'import gi; gi.require_version("Gtk", "3.0")' 2>/dev/null || echo \
    "Note: the window needs GTK 3 for Python (Debian/Ubuntu: sudo apt install python3-gi gir1.2-gtk-3.0)."
case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *) echo "Note: add ~/.local/bin to your PATH." ;;
esac
