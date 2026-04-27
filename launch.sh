#!/bin/bash
# ─────────────────────────────────────────────
#  JARVIS LAUNCHER — run this to start JARVIS
# ─────────────────────────────────────────────

echo ""
echo "  ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗"
echo "  ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝"
echo "  ██║███████║██████╔╝██║   ██║██║███████╗"
echo "  ██║██╔══██║██╔══██╗╚██╗ ██╔╝██║╚════██║"
echo "  ██║██║  ██║██║  ██║ ╚████╔╝ ██║███████║"
echo "  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝"
echo ""
echo "  Just A Rather Very Intelligent System  v4.3.0 — Voice Edition"
echo "  ─────────────────────────────────────────────────────────────"
echo ""

# ── API Keys — set these in ~/.zshrc and run: source ~/.zshrc ──────────────
# export ANTHROPIC_API_KEY="sk-ant-..."   ← required
# export NEWS_API_KEY="..."               ← optional, newsapi.org (free)
# export OPENAI_API_KEY="sk-..."          ← optional, for onyx TTS voice

if [ -z "$ANTHROPIC_API_KEY" ]; then
  echo "  ⚠️  WARNING: ANTHROPIC_API_KEY not set — JARVIS brain offline"
  echo "  Add to ~/.zshrc:  export ANTHROPIC_API_KEY='sk-ant-...'"
  echo ""
fi

if [ -z "$NEWS_API_KEY" ]; then
  echo "  ℹ️  NEWS_API_KEY not set — news features disabled (newsapi.org for free key)"
fi

if [ -z "$OPENAI_API_KEY" ]; then
  echo "  ℹ️  OPENAI_API_KEY not set — TTS will use Mac 'say' Daniel voice (still great)"
fi

echo ""

# ── Install Python deps if missing ──────────────────────────────────────────
if ! python3 -c "import flask" 2>/dev/null; then
  echo "  📦 Installing Python dependencies..."
  pip3 install -r requirements.txt
  echo ""
fi

# ── Check Whisper model ──────────────────────────────────────────────────────
if ! python3 -c "import whisper" 2>/dev/null; then
  echo "  📦 Installing openai-whisper (this may take a minute)..."
  pip3 install openai-whisper
  echo ""
fi

echo "  🎙️  Voice input:  Whisper (local, offline)"
if [ -n "$OPENAI_API_KEY" ]; then
  echo "  🔊  Voice output: OpenAI TTS — onyx voice"
else
  echo "  🔊  Voice output: Mac say — Daniel (British)"
fi
echo ""
echo "  🚀  Starting JARVIS on http://localhost:5005"
echo ""
echo "  Controls:"
echo "    • Click 🎙️ mic button  — start/stop recording"
echo "    • Spacebar             — push-to-talk (when not typing)"
echo "    • Press J              — focus text input"
echo ""

# Activate venv so all installed packages are available
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -d "$SCRIPT_DIR/venv" ]; then
  source "$SCRIPT_DIR/venv/bin/activate"
  echo "  ✅  venv activated"
fi

# Open browser after short delay
(sleep 2 && open http://localhost:5005) &

python "$SCRIPT_DIR/app.py"
