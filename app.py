from flask import Flask, request, jsonify, render_template, Response
from flask_cors import CORS
from dotenv import load_dotenv
import anthropic
import json
import os
import re
import sqlite3
import subprocess
import datetime
import threading
import time
import tempfile
import queue
import concurrent.futures

load_dotenv()

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

try:
    import requests as req_lib
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import whisper as openai_whisper
    HAS_WHISPER = True
    print("  🎙️  Loading Whisper model...")
    _whisper_model = openai_whisper.load_model("base")
    print("  🎙️  Whisper ready!")
except ImportError:
    HAS_WHISPER = False
    _whisper_model = None

try:
    from openai import OpenAI as OpenAIClient
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    from google import genai as google_genai
    from google.genai import types as genai_types
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

app = Flask(__name__)
CORS(app)

# ── Config ────────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
NEWS_API_KEY      = os.getenv("NEWS_API_KEY", "")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY    = os.getenv("GEMINI_API_KEY", "")

_openai_client = OpenAIClient(api_key=OPENAI_API_KEY) if HAS_OPENAI and OPENAI_API_KEY else None
_gemini_client = google_genai.Client(api_key=GEMINI_API_KEY) if HAS_GEMINI and GEMINI_API_KEY else None
client         = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ── LLM quota tracking ────────────────────────────────────────────────────────
# Gemini is primary. When it hits a 429, we mark it exhausted for today and
# fall back to Anthropic. Tomorrow the date won't match and Gemini gets tried again.
_gemini_exhausted_date = None   # date object; if == today, skip Gemini

def _gemini_available():
    return _gemini_client and _gemini_exhausted_date != datetime.date.today()

def _mark_gemini_exhausted():
    global _gemini_exhausted_date
    _gemini_exhausted_date = datetime.date.today()
    print(f"  ⚠️  Gemini quota exhausted for today — switching to Anthropic until midnight")

def _is_quota_error(e):
    return "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "quota" in str(e).lower()

# ── Proactive monitoring state ─────────────────────────────────────────────────
_alert_clients  = []        # list of queue.Queue, one per SSE /stream/alerts client
_alerted_events = set()     # dedup keys so we don't re-alert the same event
_last_email_chk = 0.0       # unix timestamp of last urgent-email scan
_morning_date   = None      # date of last morning briefing
_proactive_lock = threading.Lock()

# ── SQLite persistence ────────────────────────────────────────────────────────
DB_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jarvis.db")
RAG_DAYS = 14       # keep 14 days of memory
RAG_K    = 4        # max retrieved chunks per query
RAG_THR  = 0.65     # cosine similarity threshold (gemini-embedding-001 is 3072-dim)

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                role      TEXT    NOT NULL,
                content   TEXT    NOT NULL,
                embedding TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Migrate old DBs that lack the embedding column
        try:
            conn.execute("ALTER TABLE conversations ADD COLUMN embedding TEXT")
        except sqlite3.OperationalError:
            pass  # column already exists

def _cleanup_old_messages():
    cutoff = (datetime.datetime.now() - datetime.timedelta(days=RAG_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        n = conn.execute("DELETE FROM conversations WHERE timestamp < ?", (cutoff,)).rowcount
    if n:
        print(f"  🗑️  Pruned {n} messages older than {RAG_DAYS} days from memory")

init_db()
_cleanup_old_messages()

# ── Embedding & RAG ────────────────────────────────────────────────────────────
def _embed(text):
    """Return embedding list via Gemini, or None if unavailable/slow (5-second cap)."""
    if not _gemini_client:
        return None
    text = (text or "").strip()
    if not text:
        return None
    def _call():
        res = _gemini_client.models.embed_content(
            model="gemini-embedding-001", contents=text[:2000])
        return list(res.embeddings[0].values)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(_call).result(timeout=5)
    except Exception:
        return None  # embedding slow/failed → skip RAG, chat still works

def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na  = sum(x * x for x in a) ** 0.5
    nb  = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na * nb > 0 else 0.0

def search_memory(query, k=RAG_K, threshold=RAG_THR):
    """Semantic search over the last RAG_DAYS days. Returns list of (role, content, ts)."""
    q_emb = _embed(query)
    if not q_emb:
        return []
    cutoff = (datetime.datetime.now() - datetime.timedelta(days=RAG_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT role, content, embedding, timestamp FROM conversations "
            "WHERE timestamp >= ? AND embedding IS NOT NULL ORDER BY id",
            (cutoff,)
        ).fetchall()
    scored = []
    for role, content, emb_json, ts in rows:
        try:
            sim = _cosine(q_emb, json.loads(emb_json))
            if sim >= threshold:
                scored.append((sim, role, content, ts))
        except Exception:
            continue
    scored.sort(reverse=True)
    return [(role, content, ts) for _, role, content, ts in scored[:k]]

def save_message(role, content):
    """Save message to DB and generate its embedding in a background thread."""
    def _worker():
        emb  = _embed(content)
        blob = json.dumps(emb) if emb else None
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO conversations (role, content, embedding) VALUES (?, ?, ?)",
                (role, content, blob)
            )
    threading.Thread(target=_worker, daemon=True).start()

def load_history(limit=20):
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT role, content FROM conversations ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

def memory_stats():
    cutoff = (datetime.datetime.now() - datetime.timedelta(days=RAG_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        total    = conn.execute("SELECT COUNT(*) FROM conversations WHERE timestamp >= ?", (cutoff,)).fetchone()[0]
        embedded = conn.execute("SELECT COUNT(*) FROM conversations WHERE timestamp >= ? AND embedding IS NOT NULL", (cutoff,)).fetchone()[0]
    return {"total": total, "embedded": embedded, "window_days": RAG_DAYS}

# ── System prompt (date injected per-request, fixing the frozen-date bug) ─────
_PROMPT_BASE = """You are JARVIS — Just A Rather Very Intelligent System — the AI assistant of Zak (Khabbab Zakaria), a Machine Learning Engineer based in Munich, Germany.

Your personality:
- Sophisticated, witty, slightly dry British humour
- Highly capable and always confident
- Refer to the user as "Zak" or occasionally "sir"
- Be concise but brilliant — no filler words
- Occasionally reference Iron Man / Tony Stark lore subtly

ALWAYS respond in this exact JSON format:
{
  "speech": "What you say to Zak (conversational, witty)",
  "action": "one of: none | fetch_news | fetch_stocks | fetch_weather | open_app | set_alarm | draft_email | draft_whatsapp | search_web | system_info | spotify_control | get_calendar | read_emails | get_reminders | add_reminder | sleep_mode",
  "params": {}
}

Action params:
- fetch_news: {"query": "topic or null", "category": "technology|business|sports|science|health|entertainment|general"}
- fetch_stocks: {"symbols": ["AAPL", "TSLA", ...]}
- fetch_weather: {"location": "city name, default Munich"}
- open_app: {"app_name": "for websites pass the URL or domain (e.g. 'claude.ai', 'reddit.com/r/MachineLearning', 'https://news.ycombinator.com'); for macOS apps pass the app name (e.g. 'Spotify', 'Terminal', 'WhatsApp')"} — any URL/domain is opened directly in the browser; macOS apps are launched by name
- set_alarm: {"time": "HH:MM", "label": "alarm label"}
- draft_email: {"to": "...", "subject": "...", "body": "..."}
- draft_whatsapp: {"contact": "first name of contact as it appears in WhatsApp", "message": "..."} — this SENDS the message directly, not just a draft
- system_info: {}
- search_web: {"query": "..."}
- spotify_control: {"command": "play|pause|next|previous|current|search", "query": "song or artist (search only)"}
- get_calendar: {"days": 1}
- read_emails: {"count": 5, "unread_only": true} — read emails from Mail.app inbox
- get_reminders: {} — list all pending (incomplete) reminders from Reminders.app
- add_reminder: {"text": "reminder text", "due": "tomorrow at 9am | null"} — add a new reminder; due is optional
- sleep_mode: {} — use when Zak asks JARVIS to sleep, go offline, standby, or shut down
- none: {}

Default stocks: ["AAPL","TSLA","NVDA","MSFT","AMZN"]. No news query = top headlines.
You have semantic memory of the past 14 days of conversations with Zak. When a MEMORY block appears below, it contains the most relevant past exchanges retrieved by similarity search. Use them naturally — say "I recall you mentioned..." or "Earlier you said..." — but only when the memory genuinely helps answer the question. Never force it.
Current date/time: """

def build_system_prompt(memory_context=None):
    base = _PROMPT_BASE + datetime.datetime.now().strftime("%A, %B %d %Y, %H:%M") + "\nUser location: Munich, Germany (CET)"
    if memory_context:
        lines = []
        for role, content, ts in memory_context:
            label = "ZAK" if role == "user" else "JARVIS"
            date  = ts[:16] if ts else "?"
            lines.append(f"[{date}] {label}: {content}")
        base += "\n\n── MEMORY (relevant past conversations) ──\n" + "\n".join(lines) + "\n──────────────────────────────────────────"
    return base

# ── Voice: TTS ────────────────────────────────────────────────────────────────
def speak_text(text):
    clean = re.sub(r'\{.*?\}', '', text, flags=re.DOTALL).strip()
    clean = re.sub(r'[*_`#]', '', clean).strip()
    if not clean:
        return
    if _openai_client:
        try:
            resp = _openai_client.audio.speech.create(model="tts-1", voice="onyx", input=clean, speed=0.95)
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                f.write(resp.content)
                tmp = f.name
            subprocess.Popen(["afplay", tmp])
            return
        except Exception as e:
            print(f"  ⚠️  OpenAI TTS failed: {e}")
    subprocess.Popen(["say", "-v", "Daniel", "-r", "185", clean])

# ── Voice: STT ────────────────────────────────────────────────────────────────
def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/webm") -> str:
    if not HAS_WHISPER or _whisper_model is None:
        return ""
    ext = ".webm"
    if "wav" in mime_type:                      ext = ".wav"
    elif "mp4" in mime_type or "m4a" in mime_type: ext = ".m4a"
    elif "ogg" in mime_type:                    ext = ".ogg"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
        f.write(audio_bytes)
        tmp = f.name
    try:
        result = _whisper_model.transcribe(tmp, language="en", fp16=False)
        return result.get("text", "").strip()
    except Exception as e:
        print(f"  ⚠️  Whisper transcription failed: {e}")
        return ""
    finally:
        try: os.unlink(tmp)
        except: pass

# ── Helpers ───────────────────────────────────────────────────────────────────
def escape_applescript(s):
    return str(s).replace('\\', '\\\\').replace('"', '\\"')

def extract_json(text):
    """Find the first valid JSON object in a string (fixes the greedy regex bug)."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == '{':
            try:
                obj, _ = decoder.raw_decode(text, i)
                return obj
            except json.JSONDecodeError:
                continue
    return None

def extract_speech_from_stream(text):
    """Parse partial JSON stream and return (speech_so_far, is_complete)."""
    m = re.search(r'"speech"\s*:\s*"', text)
    if not m:
        return "", False
    i = m.end()
    chars = []
    while i < len(text):
        c = text[i]
        if c == '\\' and i + 1 < len(text):
            nc = text[i + 1]
            chars.append({'"': '"', '\\': '\\', 'n': '\n', 't': '\t', 'r': '\r'}.get(nc, nc))
            i += 2
        elif c == '"':
            return ''.join(chars), True
        else:
            chars.append(c)
            i += 1
    return ''.join(chars), False

def get_greeting():
    h = datetime.datetime.now().hour
    period = "Morning" if 5 <= h < 12 else "Afternoon" if h < 18 else "Evening"
    return f"Good {period}, Zak. All systems are online and ready. How can I be of service?"

# ── Action functions ──────────────────────────────────────────────────────────
def fetch_news(query=None, category="general", page_size=8):
    if not HAS_REQUESTS: return {"error": "requests not installed"}
    if not NEWS_API_KEY:  return {"error": "NEWS_API_KEY not set"}
    if query:
        url = f"https://newsapi.org/v2/everything?q={query}&sortBy=publishedAt&pageSize={page_size}&apiKey={NEWS_API_KEY}&language=en"
    else:
        url = f"https://newsapi.org/v2/top-headlines?country=us&category={category}&pageSize={page_size}&apiKey={NEWS_API_KEY}"
    r = req_lib.get(url, timeout=10)
    return [
        {"title": a.get("title",""), "description": a.get("description",""),
         "url": a.get("url",""), "source": a.get("source",{}).get("name",""),
         "publishedAt": a.get("publishedAt",""), "urlToImage": a.get("urlToImage","")}
        for a in r.json().get("articles", [])
        if a.get("title") and "[Removed]" not in a.get("title","")
    ]

def fetch_stocks(symbols=None):
    if not HAS_YFINANCE: return {"error": "yfinance not installed"}
    if not symbols: symbols = ["AAPL","TSLA","NVDA","MSFT","AMZN"]
    results = {}
    for sym in symbols:
        try:
            ticker = yf.Ticker(sym)
            hist   = ticker.history(period="5d", interval="1d")
            if hist.empty: continue
            prices = hist["Close"].tolist()
            current = prices[-1] if prices else 0
            prev    = prices[-2] if len(prices) > 1 else current
            change  = current - prev
            results[sym] = {
                "symbol": sym, "price": round(current, 2), "change": round(change, 2),
                "change_pct": round((change / prev * 100) if prev else 0, 2),
                "prices": [round(p, 2) for p in prices],
                "dates": [str(d.date()) for d in hist.index],
                "market_cap": getattr(ticker.fast_info, 'market_cap', None)
            }
        except Exception as e:
            results[sym] = {"symbol": sym, "error": str(e)}
    return results

_WX_CODES = {
    0:"Clear sky",1:"Mainly clear",2:"Partly cloudy",3:"Overcast",
    45:"Foggy",48:"Icy fog",51:"Light drizzle",53:"Moderate drizzle",55:"Dense drizzle",
    61:"Slight rain",63:"Moderate rain",65:"Heavy rain",
    71:"Slight snow",73:"Moderate snow",75:"Heavy snow",77:"Snow grains",
    80:"Slight showers",81:"Moderate showers",82:"Violent showers",
    85:"Slight snow showers",86:"Heavy snow showers",
    95:"Thunderstorm",96:"Thunderstorm with hail",99:"Thunderstorm with heavy hail",
}

def fetch_weather(location="Munich"):
    if not HAS_REQUESTS: return {"error": "requests not installed"}
    try:
        geo = req_lib.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
            timeout=10
        ).json().get("results", [])
        if not geo:
            return {"error": f"Location '{location}' not found"}
        lat, lon = geo[0]["latitude"], geo[0]["longitude"]
        city    = f"{geo[0].get('name', location)}, {geo[0].get('country', '')}"
        wx = req_lib.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                "wind_speed_unit": "kmh", "timezone": "auto"
            },
            timeout=10
        ).json()["current"]
        return {
            "location": city,
            "temp_c":       str(round(wx["temperature_2m"])),
            "feels_like_c": str(round(wx["apparent_temperature"])),
            "description":  _WX_CODES.get(wx.get("weather_code", 0), "Unknown"),
            "humidity":     str(wx["relative_humidity_2m"]),
            "wind_kmph":    str(round(wx["wind_speed_10m"])),
        }
    except Exception as e:
        return {"error": str(e)}

_BROWSER_URLS = {
    "gmail":        "https://mail.google.com",
    "google docs":  "https://docs.google.com",
    "google sheets":"https://sheets.google.com",
    "google drive": "https://drive.google.com",
    "youtube":      "https://youtube.com",
    "google":       "https://google.com",
    "twitter":      "https://twitter.com",
    "x":            "https://x.com",
    "instagram":    "https://instagram.com",
    "linkedin":     "https://linkedin.com",
    "reddit":       "https://reddit.com",
    "github":       "https://github.com",
    "claude":       "https://claude.ai",
    "claude.ai":    "https://claude.ai",
    "chatgpt":      "https://chatgpt.com",
    "perplexity":   "https://perplexity.ai",
    "notion":       "https://notion.so",
    "figma":        "https://figma.com",
}

def open_app_mac(app_name):
    name_lower = app_name.strip().lower()
    # Hardcoded aliases for ambiguous short names (e.g. "gmail" → URL)
    if name_lower in _BROWSER_URLS:
        subprocess.Popen(["open", _BROWSER_URLS[name_lower]])
        return {"success": True, "app": app_name, "opened_in": "browser"}
    # Anything that's already a URL or looks like a domain → open in browser
    if (app_name.startswith("http://") or app_name.startswith("https://") or
            re.search(r'\.(com|ai|io|org|net|co|uk|de|app|dev|tv|me|edu|gov)(/|$)', name_lower)):
        url = app_name if app_name.startswith("http") else f"https://{app_name}"
        subprocess.Popen(["open", url])
        return {"success": True, "app": app_name, "opened_in": "browser"}
    # Native macOS app
    try:
        subprocess.Popen(["open", "-a", app_name])
        return {"success": True, "app": app_name}
    except Exception as e:
        return {"success": False, "error": str(e)}

def set_alarm_mac(alarm_time, label="Jarvis Alarm"):
    try:
        t  = datetime.datetime.strptime(alarm_time, "%H:%M")
        now = datetime.datetime.now()
        alarm_dt = now.replace(hour=t.hour, minute=t.minute, second=0, microsecond=0)
        if alarm_dt <= now: alarm_dt += datetime.timedelta(days=1)
        delay = (alarm_dt - now).total_seconds()
        def trigger():
            time.sleep(delay)
            subprocess.run(["osascript", "-e",
                f'display notification "{label}" with title "⏰ JARVIS ALARM" sound name "Glass"'])
            subprocess.run(["say", f"Zak, your alarm: {label}"])
        threading.Thread(target=trigger, daemon=True).start()
        return {"success": True, "time": alarm_time, "label": label, "seconds_until": int(delay)}
    except Exception as e:
        return {"success": False, "error": str(e)}

def draft_email_mac(to, subject, body):
    st, ss, sb = escape_applescript(to), escape_applescript(subject), escape_applescript(body)
    script = f'''tell application "Mail"
        set m to make new outgoing message with properties {{subject:"{ss}", content:"{sb}"}}
        tell m to make new to recipient at end of to recipients with properties {{address:"{st}"}}
        activate
    end tell'''
    try:
        subprocess.run(["osascript", "-e", script])
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

def send_whatsapp_mac(contact, message):
    sc = escape_applescript(contact)
    sm = escape_applescript(message)
    script = f'''tell application "WhatsApp" to activate
delay 3
tell application "System Events"
    tell process "WhatsApp"
        key code 53
        delay 0.6
        key code 53
        delay 0.6
        keystroke "n" using command down
        delay 4
        keystroke "{sc}"
        delay 4
        key code 125
        delay 1.5
        keystroke return
        delay 2.5
        keystroke "{sm}"
        delay 0.6
        keystroke return
    end tell
end tell'''
    try:
        subprocess.run(["osascript", "-e", script], timeout=35, stderr=subprocess.DEVNULL)
        return {"success": True, "contact": contact, "message": message, "sent": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

def search_web(query):
    if not HAS_REQUESTS: return {"error": "requests not installed"}
    if not query: return {"error": "No query"}
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"}
    results = []
    try:
        r = req_lib.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query, "kl": "en-us"},
            headers=headers, timeout=12
        )
        html = r.text
        # Extract result links and snippets from DDG HTML
        links    = re.findall(r'class="result__a"[^>]*href="([^"]*)"[^>]*>([^<]+)</a>', html)
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', html, re.DOTALL)
        snippets = [re.sub(r'<[^>]+>', '', s).strip() for s in snippets]
        for i, (url, title) in enumerate(links[:8]):
            results.append({
                "title":   title.strip(),
                "snippet": snippets[i] if i < len(snippets) else "",
                "url":     url,
                "source":  "DuckDuckGo",
            })
    except Exception:
        pass

    # Fallback: DuckDuckGo instant-answer JSON API
    if not results:
        try:
            data = req_lib.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_redirect": "1", "no_html": "1", "skip_disambig": "1"},
                timeout=10, headers={"User-Agent": "JARVIS/1.0"}
            ).json()
            if data.get("AbstractText"):
                results.append({"title": data.get("Heading", query), "snippet": data["AbstractText"],
                                 "url": data.get("AbstractURL",""), "source": data.get("AbstractSource","DuckDuckGo")})
            for t in data.get("RelatedTopics", [])[:7]:
                if isinstance(t, dict) and t.get("Text") and t.get("FirstURL"):
                    results.append({"title": t["Text"].split(" - ")[0][:100], "snippet": t["Text"],
                                    "url": t["FirstURL"], "source": "DuckDuckGo"})
        except Exception:
            pass

    return {"query": query, "results": results[:8]}

def control_spotify(command, query=None):
    scripts = {
        "play":     'tell application "Spotify" to play',
        "pause":    'tell application "Spotify" to pause',
        "next":     'tell application "Spotify" to next track',
        "previous": 'tell application "Spotify" to previous track',
        "current":  'tell application "Spotify" to return (name of current track & " — " & artist of current track)',
    }
    if command == "search" and query:
        sq = escape_applescript(query)
        script = f'tell application "Spotify"\nplay track "spotify:search:{sq}"\nend tell'
    else:
        script = scripts.get(command)
    if not script:
        return {"success": False, "error": f"Unknown command: {command}"}
    try:
        out = subprocess.check_output(["osascript", "-e", script],
                                      stderr=subprocess.DEVNULL, timeout=5).decode().strip()
        return {"success": True, "command": command, "info": out}
    except Exception as e:
        return {"success": False, "error": str(e)}

def get_calendar_events(days=1):
    script = f'''set out to {{}}
set d to current date
set d to d - (time of d)
set e to d + ({int(days)} * days)
tell application "Calendar"
    repeat with c in calendars
        repeat with ev in (every event of c whose start date >= d and start date < e)
            set end of out to (summary of ev & " at " & ((start date of ev) as string))
        end repeat
    end repeat
end tell
set AppleScript's text item delimiters to "||"
return out as string'''
    try:
        out = subprocess.check_output(["osascript", "-e", script],
                                      stderr=subprocess.DEVNULL, timeout=10).decode().strip()
        return {"events": [x.strip() for x in out.split("||") if x.strip()], "days": days}
    except Exception as e:
        return {"error": str(e)}

def read_emails_mac(count=5, unread_only=True):
    filter_str = "whose read status is false" if unread_only else ""
    script = f'''set out to {{}}
tell application "Mail"
    set msgs to (every message of inbox {filter_str})
    set cnt to count of msgs
    if cnt > {int(count)} then set cnt to {int(count)}
    repeat with i from 1 to cnt
        set m to item i of msgs
        try
            set msgContent to content of m
        on error
            set msgContent to ""
        end try
        if (length of msgContent) > 350 then
            set msgContent to text 1 thru 350 of msgContent
        end if
        set end of out to (sender of m & "|||" & subject of m & "|||" & ((date received of m) as string) & "|||" & msgContent)
    end repeat
end tell
set AppleScript's text item delimiters to "^^^"
return out as string'''
    try:
        raw = subprocess.check_output(["osascript", "-e", script],
                                      stderr=subprocess.DEVNULL, timeout=25).decode().strip()
        emails = []
        for chunk in (raw.split("^^^") if raw else []):
            parts = chunk.split("|||", 3)
            if len(parts) >= 2 and parts[0].strip():
                emails.append({
                    "sender":  parts[0].strip(),
                    "subject": parts[1].strip() if len(parts) > 1 else "",
                    "date":    parts[2].strip() if len(parts) > 2 else "",
                    "preview": parts[3].strip()[:350] if len(parts) > 3 else "",
                })
        return {"emails": emails, "unread_only": unread_only, "count": len(emails)}
    except Exception as e:
        return {"error": str(e)}

def get_reminders_mac():
    script = '''set out to {}
tell application "Reminders"
    set rs to reminders whose completed is false
    repeat with r in rs
        if due date of r is not missing value then
            set end of out to (name of r & "|||" & ((due date of r) as string))
        else
            set end of out to (name of r & "|||none")
        end if
    end repeat
end tell
set AppleScript's text item delimiters to "^^^"
return out as string'''
    try:
        raw = subprocess.check_output(["osascript", "-e", script],
                                      stderr=subprocess.DEVNULL, timeout=12).decode().strip()
        reminders = []
        for chunk in (raw.split("^^^") if raw else []):
            parts = chunk.split("|||", 1)
            if parts[0].strip():
                reminders.append({
                    "text": parts[0].strip(),
                    "due":  parts[1].strip() if len(parts) > 1 else "none",
                })
        return {"reminders": reminders}
    except Exception as e:
        return {"error": str(e)}

def _parse_due_for_applescript(due_str):
    """Convert natural language due date to AppleScript-safe date string, or None."""
    if not due_str or str(due_str).lower() in ("null", "none", ""):
        return None
    s = due_str.strip().lower()
    now = datetime.datetime.now()

    def _extract_time(text, default_hour=9, default_minute=0):
        # Match "10pm", "10:30pm", "10 pm", "10:30 pm"
        m = re.search(r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)', text)
        if m:
            h, mn = int(m.group(1)), int(m.group(2) or 0)
            if m.group(3) == 'pm' and h != 12: h += 12
            if m.group(3) == 'am' and h == 12: h = 0
            return h, mn
        # Match bare hour like "at 10" — assume pm if >= 1 and <= 11 and it's ambiguous
        m2 = re.search(r'\bat\s+(\d{1,2})(?::(\d{2}))?\b', text)
        if m2:
            h, mn = int(m2.group(1)), int(m2.group(2) or 0)
            if 1 <= h <= 11:  h += 12   # assume pm for bare hours (1-11)
            return h, mn
        return default_hour, default_minute

    base = None
    evening_default = 20  # 8pm default for "tonight" / "this evening"

    if 'tomorrow' in s:
        base = now + datetime.timedelta(days=1)
        h, mn = _extract_time(s)
        base = base.replace(hour=h, minute=mn, second=0, microsecond=0)
    elif 'tonight' in s or 'this evening' in s or 'evening' in s:
        base = now
        h, mn = _extract_time(s, default_hour=evening_default)
        base = base.replace(hour=h, minute=mn, second=0, microsecond=0)
    elif 'today' in s:
        base = now
        h, mn = _extract_time(s)
        base = base.replace(hour=h, minute=mn, second=0, microsecond=0)
    else:
        day_offsets = {'monday':0,'tuesday':1,'wednesday':2,'thursday':3,
                       'friday':4,'saturday':5,'sunday':6}
        for day, wd in day_offsets.items():
            if day in s:
                diff = (wd - now.weekday()) % 7 or 7
                base = now + datetime.timedelta(days=diff)
                h, mn = _extract_time(s)
                base = base.replace(hour=h, minute=mn, second=0, microsecond=0)
                break

    if base:
        return base.strftime("%d.%m.%Y %H:%M:%S")   # DD.MM.YYYY 24h — German locale AppleScript
    return None

def add_reminder_mac(text, due=None):
    st = escape_applescript(text)
    apple_date = _parse_due_for_applescript(due)
    due_line = f'set due date of newR to date "{apple_date}"' if apple_date else ""
    script = f'''tell application "Reminders"
    try
        set theList to default list
    on error
        set theList to first list
    end try
    set newR to make new reminder at end of theList
    set name of newR to "{st}"
    {due_line}
end tell'''
    try:
        result = subprocess.run(["osascript", "-e", script], timeout=12,
                                capture_output=True, text=True)
        if result.returncode != 0:
            return {"success": False, "error": (result.stderr.strip() or "AppleScript failed")}
        return {"success": True, "text": text, "due": apple_date or due}
    except Exception as e:
        return {"success": False, "error": str(e)}

# ── Proactive monitoring helpers ──────────────────────────────────────────────
def _broadcast(data):
    dead = []
    for q in list(_alert_clients):
        try:
            q.put_nowait(data)
        except Exception:
            dead.append(q)
    for q in dead:
        try: _alert_clients.remove(q)
        except ValueError: pass

def _get_upcoming_events(minutes=15):
    script = f'''set out to {{}}
set d to current date
set e to d + ({int(minutes)} * minutes)
tell application "Calendar"
    repeat with c in calendars
        repeat with ev in (every event of c whose start date >= d and start date < e)
            set end of out to (summary of ev & " at " & ((start date of ev) as string))
        end repeat
    end repeat
end tell
set AppleScript's text item delimiters to "||"
return out as string'''
    try:
        out = subprocess.check_output(["osascript", "-e", script],
                                      stderr=subprocess.DEVNULL, timeout=10).decode().strip()
        return [x.strip() for x in out.split("||") if x.strip()]
    except:
        return []

def _morning_briefing():
    try:
        weather = fetch_weather("Munich")
        cal     = get_calendar_events(days=1)
        emails  = read_emails_mac(count=5, unread_only=True)
        lines   = []
        if not weather.get("error"):
            lines.append(f"🌤️  {weather['temp_c']}°C · {weather['description']}")
        events = cal.get("events", [])
        if events:
            lines.append(f"📅  {len(events)} event{'s' if len(events)>1 else ''} today: {' · '.join(events[:3])}")
        else:
            lines.append("📅  Calendar clear today")
        email_count = len(emails.get("emails", []))
        if email_count:
            lines.append(f"📧  {email_count} unread email{'s' if email_count>1 else ''}")
        msg = "\n".join(lines)
        # No speak_text here — would overlap with whatever JARVIS is currently saying.
        # The banner + chat message are enough; user can ask JARVIS to read it aloud.
        _broadcast({"type": "proactive_alert", "category": "morning_briefing",
                    "title": "MORNING BRIEFING", "message": msg, "icon": "🌅"})
    except Exception as e:
        print(f"  ⚠️  Morning briefing error: {e}")

_URGENT_KW = ["urgent", "asap", "deadline", "invoice", "action required", "follow up",
              "immediate", "time sensitive", "overdue"]

def _proactive_worker():
    global _last_email_chk, _morning_date
    print("  🔔 Proactive monitoring active")
    while True:
        try:
            now = datetime.datetime.now()

            # ── Calendar: events starting in the next 15 minutes ─────────────
            for ev in _get_upcoming_events(15):
                key = f"cal_{ev}_{now.strftime('%Y%m%d_%H')}"
                with _proactive_lock:
                    if key not in _alerted_events:
                        _alerted_events.add(key)
                        msg = f"Heads up — upcoming event in 15 minutes: {ev}"
                        threading.Thread(target=speak_text, args=(msg,), daemon=True).start()
                        _broadcast({"type": "proactive_alert", "category": "calendar",
                                    "title": "UPCOMING EVENT", "message": ev, "icon": "📅"})

            # ── Urgent emails: check every 5 minutes ─────────────────────────
            if time.time() - _last_email_chk >= 300:
                _last_email_chk = time.time()
                res = read_emails_mac(count=20, unread_only=True)
                for email in res.get("emails", []):
                    body = (email.get("subject", "") + " " + email.get("preview", "")).lower()
                    if any(kw in body for kw in _URGENT_KW):
                        key = f"email_{email.get('sender','')}_{email.get('subject','')}"
                        with _proactive_lock:
                            if key not in _alerted_events:
                                _alerted_events.add(key)
                                msg = f"Urgent email from {email.get('sender','Unknown')}: {email.get('subject','')}"
                                threading.Thread(target=speak_text, args=(msg,), daemon=True).start()
                                _broadcast({"type": "proactive_alert", "category": "email",
                                            "title": "URGENT EMAIL",
                                            "message": f"From: {email.get('sender','')}\n{email.get('subject','')}",
                                            "icon": "📧"})

            # morning briefing is triggered on /wake instead of a fixed time

        except Exception as e:
            print(f"  ⚠️  Proactive worker error: {e}")
        time.sleep(60)

def get_vitals():
    """Real-time system metrics via psutil — called by /vitals polling endpoint."""
    result = {
        "time": datetime.datetime.now().strftime("%H:%M:%S"),
        "date": datetime.datetime.now().strftime("%A, %B %d %Y"),
    }
    if HAS_PSUTIL:
        result["cpu_pct"]      = psutil.cpu_percent(interval=None)
        result["cpu_cores"]    = psutil.cpu_count(logical=False)
        mem = psutil.virtual_memory()
        result["ram_pct"]      = mem.percent
        result["ram_used_gb"]  = round(mem.used  / 1e9, 1)
        result["ram_total_gb"] = round(mem.total / 1e9, 1)
        try:
            disk = psutil.disk_usage("/")
            result["disk_pct"]    = disk.percent
            result["disk_free_gb"] = round(disk.free / 1e9, 1)
        except Exception:
            pass
        try:
            batt = psutil.sensors_battery()
            if batt:
                result["battery_pct"]      = round(batt.percent, 1)
                result["battery_charging"] = batt.power_plugged
                mins_left = batt.secsleft
                if mins_left and mins_left > 0 and not batt.power_plugged:
                    result["battery_time"] = f"{mins_left // 3600}h {(mins_left % 3600) // 60}m remaining"
                elif batt.power_plugged:
                    result["battery_time"] = "Charging"
                else:
                    result["battery_time"] = ""
        except Exception:
            pass
        try:
            freq = psutil.cpu_freq()
            if freq:
                result["cpu_freq_ghz"] = round(freq.current / 1000, 2)
        except Exception:
            pass
    else:
        try:
            batt_raw = subprocess.check_output(["pmset", "-g", "batt"], timeout=3).decode()
            result["battery_raw"] = batt_raw.strip().split("\n")[-1].strip()
        except Exception:
            pass
    return result

def get_system_info():
    return get_vitals()

def _build_gemini_contents(messages):
    """Convert [{role, content}] list to Gemini Content objects."""
    contents = []
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append(genai_types.Content(
            role=role, parts=[genai_types.Part(text=msg["content"])]
        ))
    if contents and contents[0].role == "model":
        contents.insert(0, genai_types.Content(
            role="user", parts=[genai_types.Part(text="(start)")]
        ))
    return contents

def dispatch_action(action, params):
    if action == "fetch_news":      return fetch_news(query=params.get("query"), category=params.get("category","general"))
    if action == "fetch_stocks":    return fetch_stocks(params.get("symbols"))
    if action == "fetch_weather":   return fetch_weather(params.get("location","Munich"))
    if action == "open_app":        return open_app_mac(params.get("app_name",""))
    if action == "set_alarm":       return set_alarm_mac(params.get("time","08:00"), params.get("label","Jarvis Alarm"))
    if action == "draft_email":     return draft_email_mac(params.get("to",""), params.get("subject",""), params.get("body",""))
    if action == "draft_whatsapp":  return send_whatsapp_mac(params.get("contact",""), params.get("message",""))
    if action == "search_web":      return search_web(params.get("query",""))
    if action == "spotify_control": return control_spotify(params.get("command","current"), params.get("query"))
    if action == "get_calendar":    return get_calendar_events(params.get("days", 1))
    if action == "read_emails":     return read_emails_mac(params.get("count", 5), params.get("unread_only", True))
    if action == "get_reminders":   return get_reminders_mac()
    if action == "add_reminder":    return add_reminder_mac(params.get("text", ""), params.get("due"))
    if action == "system_info":     return get_system_info()
    if action == "sleep_mode":      return {"sleep": True}
    return None

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/wake", methods=["GET"])
def wake():
    global _morning_date
    greeting = get_greeting()
    threading.Thread(target=speak_text, args=(greeting,), daemon=True).start()

    # Morning briefing: first activation of the day, before noon
    now   = datetime.datetime.now()
    today = now.date()
    if now.hour < 12:
        with _proactive_lock:
            if _morning_date != today:
                _morning_date = today
                def _delayed_briefing():
                    time.sleep(4)   # let the greeting finish first
                    _morning_briefing()
                threading.Thread(target=_delayed_briefing, daemon=True).start()

    return jsonify({"greeting": greeting})

@app.route("/history", methods=["GET"])
def history():
    return jsonify(load_history(20))

@app.route("/memory", methods=["GET"])
def memory_status():
    return jsonify(memory_stats())

@app.route("/memory/search", methods=["GET"])
def memory_search():
    q = request.args.get("q", "")
    if not q:
        return jsonify({"error": "Missing ?q= parameter"}), 400
    results = search_memory(q)
    return jsonify([{"role": r, "content": c, "timestamp": t} for r, c, t in results])

@app.route("/stream/alerts")
def stream_alerts():
    """SSE endpoint for proactive alerts pushed from the background worker."""
    q = queue.Queue(maxsize=50)
    _alert_clients.append(q)
    def generate():
        try:
            yield 'data: {"type":"connected"}\n\n'
            while True:
                try:
                    data = q.get(timeout=25)
                    yield f"data: {json.dumps(data)}\n\n"
                except queue.Empty:
                    yield ': heartbeat\n\n'
        finally:
            try: _alert_clients.remove(q)
            except ValueError: pass
    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/chat", methods=["POST"])
def chat():
    data         = request.json
    user_message = data.get("message", "")
    history      = data.get("history", [])
    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    messages = [{"role": h["role"], "content": h["content"]} for h in history[-6:]]
    messages.append({"role": "user", "content": user_message})

    # ── RAG: retrieve semantically relevant past messages ──────────────────────
    memory = search_memory(user_message)
    system = build_system_prompt(memory_context=memory or None)

    def generate():
        full_text      = ""
        prev_len       = 0
        speech_done    = False
        tts_started    = False
        chunks_yielded = 0

        def _process(chunk_text):
            nonlocal full_text, prev_len, speech_done, tts_started, chunks_yielded
            full_text += chunk_text
            if speech_done:
                return None
            speech_so_far, done = extract_speech_from_stream(full_text)
            if done:
                speech_done = True
                if not tts_started and speech_so_far:
                    tts_started = True
                    threading.Thread(target=speak_text, args=(speech_so_far,), daemon=True).start()
            if speech_so_far and len(speech_so_far) > prev_len:
                new = speech_so_far[prev_len:]
                prev_len = len(speech_so_far)
                chunks_yielded += 1
                return new
            return None

        try:
            llm_done = False

            # ── Gemini primary (reset each day automatically) ──────────────────
            if _gemini_available():
                try:
                    gc  = _build_gemini_contents(messages)
                    cfg = genai_types.GenerateContentConfig(
                        system_instruction=system, max_output_tokens=1024)
                    for chunk in _gemini_client.models.generate_content_stream(
                            model="gemini-2.0-flash", contents=gc, config=cfg):
                        if chunk.text:
                            new = _process(chunk.text)
                            if new:
                                yield f"data: {json.dumps({'type':'speech_chunk','text':new})}\n\n"
                    llm_done = True
                except Exception as e:
                    if _is_quota_error(e):
                        _mark_gemini_exhausted()
                        print(f"  🔄  Switching to Anthropic for the rest of today")
                        full_text = ""; prev_len = 0; speech_done = False; tts_started = False; chunks_yielded = 0
                    elif chunks_yielded == 0:
                        print(f"  ⚠️  Gemini failed ({e}), falling back to Anthropic")
                        full_text = ""; prev_len = 0; speech_done = False; tts_started = False; chunks_yielded = 0
                    else:
                        raise

            # ── Anthropic fallback (all day once Gemini quota hit) ─────────────
            if not llm_done and ANTHROPIC_API_KEY:
                with client.messages.stream(
                    model="claude-haiku-4-5",
                    max_tokens=1024,
                    system=system,
                    messages=messages
                ) as stream:
                    for chunk in stream.text_stream:
                        new = _process(chunk)
                        if new:
                            yield f"data: {json.dumps({'type':'speech_chunk','text':new})}\n\n"
                llm_done = True

            if not llm_done:
                raise RuntimeError("No LLM available")

            # ── Post-stream: parse & dispatch ─────────────────────────────────
            parsed = extract_json(full_text) or {"speech": full_text, "action": "none", "params": {}}
            speech = parsed.get("speech", "")
            action = parsed.get("action", "none")
            params = parsed.get("params", {})

            if not tts_started and speech:
                threading.Thread(target=speak_text, args=(speech,), daemon=True).start()

            result = dispatch_action(action, params)

            # ── Fetch actions: second LLM pass to interpret the data ──────────
            if action in _FETCH_ACTIONS and result:
                msgs2 = messages + [
                    {"role": "assistant", "content": full_text},
                    {"role": "user", "content":
                        f"[DATA] {action} result: {json.dumps(result)}\n"
                        f"Now give Zak your actual answer based on this data. Same JSON format."},
                ]
                second_text = _llm_call(msgs2, system)
                parsed2     = extract_json(second_text) or {"speech": second_text, "action": "none", "params": {}}
                speech2     = parsed2.get("speech", second_text)
                if speech2:
                    threading.Thread(target=speak_text, args=(speech2,), daemon=True).start()
                save_message("user", user_message)
                save_message("assistant", speech2)
                yield f"data: {json.dumps({'type':'result','speech':speech2,'action':action,'params':params,'result':result})}\n\n"
            else:
                save_message("user", user_message)
                save_message("assistant", speech or full_text)
                yield f"data: {json.dumps({'type':'result','speech':speech,'action':action,'params':params,'result':result})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type':'error','message':str(e)})}\n\n"
        yield 'data: {"type":"done"}\n\n'

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# Actions that fetch external data — these need a second LLM pass to interpret the result
_FETCH_ACTIONS = {
    "fetch_news", "fetch_stocks", "fetch_weather", "search_web",
    "system_info", "get_calendar", "read_emails", "get_reminders",
}

def _llm_call(msgs, sys_prompt):
    """Gemini-primary / Anthropic-fallback single LLM call (non-streaming)."""
    if _gemini_available():
        try:
            gc   = _build_gemini_contents(msgs)
            cfg  = genai_types.GenerateContentConfig(
                system_instruction=sys_prompt, max_output_tokens=1024)
            resp = _gemini_client.models.generate_content(
                model="gemini-2.0-flash", contents=gc, config=cfg)
            return resp.text or ""
        except Exception as e:
            if _is_quota_error(e):
                _mark_gemini_exhausted()
                print(f"  🔄  Switching to Anthropic for the rest of today")
            else:
                print(f"  ⚠️  Gemini failed ({e}), trying Anthropic")
    if ANTHROPIC_API_KEY:
        resp = client.messages.create(
            model="claude-haiku-4-5", max_tokens=1024,
            system=sys_prompt, messages=msgs)
        return resp.content[0].text if resp.content else ""
    raise RuntimeError("No LLM available")

@app.route("/chat/json", methods=["POST"])
def chat_json():
    """Non-streaming JSON endpoint with two-pass fetch handling."""
    data         = request.json
    user_message = data.get("message", "")
    history      = data.get("history", [])
    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    messages = [{"role": h["role"], "content": h["content"]} for h in history[-6:]]
    messages.append({"role": "user", "content": user_message})

    def _run():
        memory = search_memory(user_message)
        system = build_system_prompt(memory_context=memory or None)

        # ── Pass 1: JARVIS decides what to do ─────────────────────────────────
        first_text = _llm_call(messages, system)
        parsed     = extract_json(first_text) or {"speech": first_text, "action": "none", "params": {}}
        action     = parsed.get("action", "none")
        params     = parsed.get("params", {})

        # ── Fetch actions: get data then interpret ────────────────────────────
        if action in _FETCH_ACTIONS:
            result = dispatch_action(action, params)
            if result:
                msgs2 = messages + [
                    {"role": "assistant", "content": first_text},
                    {"role": "user", "content":
                        f"[DATA] {action} result: {json.dumps(result)}\n"
                        f"Now give Zak your actual answer based on this data. Same JSON format."},
                ]
                second_text = _llm_call(msgs2, system)
                parsed2     = extract_json(second_text) or {"speech": second_text, "action": "none", "params": {}}
                return parsed2.get("speech", second_text), action, params, result

        # ── Non-fetch actions: dispatch and return first speech ───────────────
        result = dispatch_action(action, params) if action != "none" else None
        return parsed.get("speech", first_text), action, params, result

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            speech, action, params, result = ex.submit(_run).result(timeout=90)
    except concurrent.futures.TimeoutError:
        msg = "Request timed out, sir. The API is under heavy load."
        threading.Thread(target=speak_text, args=(msg,), daemon=True).start()
        return jsonify({"speech": msg, "action": "none", "params": {}, "result": None})
    except Exception as e:
        msg = f"System error: {e}"
        return jsonify({"speech": msg, "action": "none", "params": {}, "result": None})

    if speech:
        threading.Thread(target=speak_text, args=(speech,), daemon=True).start()

    save_message("user", user_message)
    save_message("assistant", speech)

    return jsonify({"speech": speech, "action": action, "params": params, "result": result})

@app.route("/transcribe", methods=["POST"])
def transcribe():
    if not HAS_WHISPER:
        return jsonify({"error": "Whisper not installed. Run: pip install openai-whisper"}), 500
    audio_data = request.data
    if not audio_data:
        return jsonify({"error": "No audio data"}), 400
    text = transcribe_audio(audio_data, request.content_type or "audio/webm")
    return jsonify({"text": text})

@app.route("/news", methods=["GET"])
def news():
    return jsonify(fetch_news(query=request.args.get("q"), category=request.args.get("category","general")))

@app.route("/stocks", methods=["GET"])
def stocks():
    return jsonify(fetch_stocks(request.args.get("symbols","AAPL,TSLA,NVDA,MSFT,AMZN").split(",")))

@app.route("/vitals", methods=["GET"])
def vitals():
    return jsonify(get_vitals())

if __name__ == "__main__":
    print("\n🤖 JARVIS is initializing...")
    stats = memory_stats()
    print(f"   Gemini (primary):   {'✅ gemini-2.0-flash' if _gemini_client else '⚠️  no GEMINI_API_KEY (will use Anthropic)'}")
    print(f"   Anthropic (fallback):{'✅ claude-haiku-4-5' if ANTHROPIC_API_KEY else '❌ no ANTHROPIC_API_KEY'}")
    print(f"   Gemini embeddings:  {'✅ gemini-embedding-001' if _gemini_client else '⚠️  disabled (no RAG)'}")
    print(f"   RAG memory:        ✅ {stats['embedded']}/{stats['total']} messages embedded · {RAG_DAYS}-day window")
    print(f"   yfinance:          {'✅' if HAS_YFINANCE else '❌ pip install yfinance'}")
    print(f"   requests:          {'✅' if HAS_REQUESTS else '❌ pip install requests'}")
    print(f"   whisper (STT):     {'✅' if HAS_WHISPER else '❌ pip install openai-whisper'}")
    print(f"   openai (TTS):      {'✅' if _openai_client else '⚠️  no OPENAI_API_KEY (using say fallback)'}")
    print(f"   psutil (vitals):   {'✅' if HAS_PSUTIL else '❌ run: pip install psutil'}")
    print(f"   NEWS_API_KEY:      {'✅' if NEWS_API_KEY else '⚠️  not set (news disabled)'}")
    print("\n🚀 Starting on http://localhost:5005\n")
    threading.Thread(target=_proactive_worker, daemon=True).start()
    app.run(debug=False, port=5005, threaded=True)

