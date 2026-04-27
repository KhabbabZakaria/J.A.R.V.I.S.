# ⚡ JARVIS — Personal AI System

> *"Just A Rather Very Intelligent System"*  
> Your Iron Man-inspired personal AI assistant for Mac.

---

## 🚀 Quick Setup (5 minutes)

### 1. Get your API keys
- **Anthropic API** → https://console.anthropic.com (you already have this)
- **NewsAPI** → https://newsapi.org/register (free tier: 100 req/day)

### 2. Set environment variables
Add these to your `~/.zshrc`:
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export NEWS_API_KEY="your-newsapi-key"
```
Then: `source ~/.zshrc`

### 3. Install & Launch
```bash
cd jarvis
chmod +x launch.sh
./launch.sh
```

JARVIS will open in your browser automatically at **http://localhost:5005**

---

## 💬 What you can say to JARVIS

| Command | Action |
|---------|--------|
| "Show me today's news" | Top headlines |
| "Tech news" / "Sports news" | Category news |
| "Show AAPL, TSLA, NVDA stocks" | Stock prices + sparklines |
| "Open Spotify" | Opens Mac app |
| "Open Safari / Terminal / Slack" | Opens any Mac app |
| "Set alarm for 8:30" | Mac notification alarm |
| "Draft email to boss@company.com about..." | Opens Mail with draft |
| "Write WhatsApp to John saying..." | Generates message |
| "What's the battery / time?" | System info |

---

## 🛠️ Architecture

```
jarvis/
├── app.py          ← Flask backend (Claude brain + all integrations)
├── templates/
│   └── index.html  ← Iron Man HUD UI
├── requirements.txt
└── launch.sh       ← One-click launcher
```

**How it works:**
1. You type a command in the UI
2. Flask sends it to Claude with a system prompt defining JARVIS's personality
3. Claude returns a JSON `{speech, action, params}`
4. Backend executes the action (fetch news, get stocks, run AppleScript, etc.)
5. Results render in the HUD

---

## 🔧 Extending JARVIS

### Add a new action
1. Add the action to the system prompt in `app.py`
2. Add a handler function  
3. Add the `elif action == "your_action":` block in the `/chat` route
4. Add rendering in `handleActionResult()` in `index.html`

### Add Spotify control
```python
# In app.py
def control_spotify(command):  # play, pause, next, prev
    script = f'tell application "Spotify" to {command}'
    subprocess.run(["osascript", "-e", script])
```

### Add Calendar integration
```python
def get_calendar_events():
    script = '''
    tell application "Calendar"
        set today to current date
        -- fetch events...
    end tell
    '''
    result = subprocess.check_output(["osascript", "-e", script])
    return result.decode()
```

---

## ⚠️ Notes
- News requires NewsAPI key (free: 100 req/day, paid: unlimited)
- Stocks use yfinance (free, no key needed)
- Mac app control uses AppleScript — works on any Mac
- WhatsApp drafting is text-only (no auto-send without Accessibility permissions)
- For voice input: browser Web Speech API can be added to the frontend

---

*Built for Zak by JARVIS initialization sequence v4.2.1*
