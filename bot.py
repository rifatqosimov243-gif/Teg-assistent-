import asyncio
import io
import json
import os
import re
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from aiohttp import ClientSession, web
from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import Command, CommandStart
from aiogram.types import BufferedInputFile
from google import genai
from google.genai import types as genai_types
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID", "0"))
RENDER_EXTERNAL_URL = os.getenv("RENDER_EXTERNAL_URL", "").strip()
TIMEZONE_NAME = os.getenv("TZ_NAME", "Asia/Tashkent").strip()

if not TELEGRAM_TOKEN or not GEMINI_API_KEY:
    raise RuntimeError("TELEGRAM_TOKEN va GEMINI_API_KEY environment variable'lari o'rnatilishi shart!")

try:
    TZ = ZoneInfo(TIMEZONE_NAME)
except Exception:
    TZ = ZoneInfo("Asia/Tashkent")

TEXT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.8-flash-lite",
    "gemini-3.7-flash",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]

IMAGE_MODELS = [
    "imagen-3.0-generate-002",
    "gemini-2.5-flash-image",
    "gemini-3.8-flash",
]

TASKS_FILE = "tasks.json"
REMINDERS_FILE = "reminders.json"
PEOPLE_FILE = "contacts.json"
MAX_TG_MSG_LEN = 4000

SYSTEM_PROMPT = """
Sen foydalanuvchining kuchli shaxsiy AI yordamchisi va kunlik ko'makchisisan.
Qoidalar:
- Qisqa, lo'nda, aniq, foydali va do'stona uslubda javob ber.
- Kod, tarjima, g'oya, matn yozish, reja tuzish yoki tushuntirishda darhol amaliy natija ber.
- Asosiy til: O'zbek tili (foydalanuvchi boshqa til so'rasa, o'sha tilda javob ber).
"""

client = genai.Client(api_key=GEMINI_API_KEY)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

user_histories: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=16))
last_photo_bytes: dict[int, bytes] = {}
cached_working_model: str | None = None
model_cache_lock = asyncio.Lock()
state_lock = asyncio.Lock()


def now_local() -> datetime:
    return datetime.now(TZ)


def is_authorized(user_id: int | None) -> bool:
    if ALLOWED_USER_ID == 0:
        return True
    return user_id == ALLOWED_USER_ID


async def send_to_chat(chat_id: int, text: str):
    content = (text or "Bajarildi.").strip()
    if len(content) <= MAX_TG_MSG_LEN:
        await bot.send_message(chat_id=chat_id, text=content)
        return

    chunks = []
    while len(content) > MAX_TG_MSG_LEN:
        split_at = content.rfind("\n", 0, MAX_TG_MSG_LEN)
        if split_at == -1 or split_at < MAX_TG_MSG_LEN // 2:
            split_at = MAX_TG_MSG_LEN
        chunks.append(content[:split_at].strip())
        content = content[split_at:].strip()
    if content:
        chunks.append(content)

    for chunk in chunks:
        if chunk:
            await bot.send_message(chat_id=chat_id, text=chunk)


async def send_long_message(message: types.Message, text: str):
    await send_to_chat(message.chat.id, text)


# ==================== JSON SAQLASH ====================

def _default_state() -> dict:
    return {
        "last_chat_id": ALLOWED_USER_ID if ALLOWED_USER_ID != 0 else None,
        "daily_digest_time": "08:30",
        "last_digest_date": "",
        "pending_nudge_hours": 6,
        "last_nudge_ts": 0.0,
        "reminders": [],
    }


def _load_state() -> dict:
    base = _default_state()
    if not os.path.exists(REMINDERS_FILE):
        return base
    try:
        with open(REMINDERS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                base.update(data)
                if not isinstance(base.get("reminders"), list):
                    base["reminders"] = []
    except Exception:
        pass
    return base


def _save_state(state: dict):
    with open(REMINDERS_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _load_tasks() -> list[str]:
    if not os.path.exists(TASKS_FILE):
        return []
    try:
        with open(TASKS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return [str(x) for x in data if str(x).strip()] if isinstance(data, list) else []
    except Exception:
        return []


def _save_tasks(tasks: list[str]):
    with open(TASKS_FILE, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)


def _load_people() -> list[dict]:
    """
    Struktura:
    [
      {
        "id": 1,
        "name": "Baxtiyor",
        "chat_id": 123456789,
        "topic": "Do'stona hol-ahvol so'rash va foydali maslahat",
        "interval_hours": 24,
        "last_sent_ts": 0.0,
        "active": True
      }
    ]
    """
    if not os.path.exists(PEOPLE_FILE):
        return []
    try:
        with open(PEOPLE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_people(people: list[dict]):
    with open(PEOPLE_FILE, "w", encoding="utf-8") as f:
        json.dump(people, f, ensure_ascii=False, indent=2)


# ==================== VAZIFALAR & ESLATMALAR ====================

def add_task_item(task_text: str) -> str:
    cleaned = re.sub(r"\s+", " ", task_text).strip(" .,-\"'`")
    if not cleaned:
        return "Vazifa matnini yozing. Masalan: `Ertaga soat 9:00 da darsga borishni vazifalarga qo'sh`"
    tasks = _load_tasks()
    tasks.append(cleaned)
    _save_tasks(tasks)
    return f"Vazifa qo'shildi ({len(tasks)}-vazifa): {cleaned}"


def list_tasks_item() -> str:
    tasks = _load_tasks()
    if not tasks:
        return "Hozircha vazifalar ro'yxati bo'sh."
    lines = [f"{i + 1}. {t}" for i, t in enumerate(tasks)]
    return "Vazifalaringiz:\n" + "\n".join(lines)


def complete_task_item(num: int) -> str:
    tasks = _load_tasks()
    if not tasks:
        return "Hozircha vazifalar ro'yxati bo'sh."
    if 1 <= num <= len(tasks):
        removed = tasks.pop(num - 1)
        _save_tasks(tasks)
        return f"Bajarildi va o'chirildi: {removed}"
    return f"{num}-raqamli vazifa topilmadi. Jami {len(tasks)} ta vazifa bor."


def clear_tasks_item() -> str:
    _save_tasks([])
    return "Barcha vazifalar tozalandi."


def _parse_time_str(raw: str) -> tuple[int, int] | None:
    m = re.match(r"^(\d{1,2}):(\d{2})$", raw.strip())
    if not m:
        return None
    hh, mm = int(m.group(1)), int(m.group(2))
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return hh, mm
    return None


def schedule_reminder_sync(text: str, run_dt: datetime) -> str:
    state = _load_state()
    reminders = state["reminders"]
    next_id = max([r.get("id", 0) for r in reminders], default=0) + 1
    formatted = run_dt.strftime("%Y-%m-%d %H:%M")
    reminders.append(
        {
            "id": next_id,
            "text": text.strip(),
            "run_at": formatted,
            "sent": False,
        }
    )
    _save_state(state)
    return f"Avto-eslatma #{next_id} saqlandi: {formatted} — {text.strip()}"


def list_reminders_text() -> str:
    state = _load_state()
    active = [r for r in state["reminders"] if not r.get("sent")]
    if not active:
        return (
            "Faol avto-eslatmalar yo'q.\n"
            f"Kunlik hisobot: {state.get('daily_digest_time', '08:30')} (`/digest 08:00`)\n"
            f"Vazifa eslatish: har {state.get('pending_nudge_hours', 6)} soatda (`/remind_every 4`)"
        )
    lines = [f"#{r['id']} | {r['run_at']} — {r['text']}" for r in active]
    return "Faol avto-eslatmalar:\n" + "\n".join(lines)


def cancel_reminder_text(rem_id: int) -> str:
    state = _load_state()
    before = len(state["reminders"])
    state["reminders"] = [r for r in state["reminders"] if r.get("id") != rem_id]
    _save_state(state)
    return f"Eslatma #{rem_id} o'chirildi." if len(state["reminders"]) < before else f"#{rem_id} eslatma topilmadi."


def parse_natural_reminder(text: str) -> str | None:
    lower = text.lower().strip()
    if "eslat" not in lower:
        return None

    now = now_local()

    m_rel = re.search(r"(\d+)\s*(daqiqa|minut|soat)(?:dan)?\s*(?:keyin|so'ng|song)", lower)
    if m_rel:
        amount = int(m_rel.group(1))
        unit = m_rel.group(2)
        run_dt = now + timedelta(minutes=amount) if unit.startswith(("daqiqa", "minut")) else now + timedelta(hours=amount)
        cleaned = re.sub(r"(?i)\b\d+\s*(?:daqiqa|minut|soat)(?:dan)?\s*(?:keyin|so'ng|song)\b", " ", text)
        cleaned = re.sub(r"(?i)\b(?:menga|meni|unga)?\s*(?:eslat(?:ib\s*qo'y|ib\s*qoy)?|eslatma)\b", " ", cleaned)
        cleaned = re.sub(r"(?i)\b(?:ni|deb|haqida)\b", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,-\"'")
        return schedule_reminder_sync(cleaned or "Rejalashtirilgan ish", run_dt)

    m_time = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", lower)
    if m_time:
        hh, mm = int(m_time.group(1)), int(m_time.group(2))
        target_date = now.date()
        if "ertaga" in lower:
            target_date = (now + timedelta(days=1)).date()
        run_dt = datetime(target_date.year, target_date.month, target_date.day, hh, mm, tzinfo=TZ)
        if "ertaga" not in lower and run_dt <= now:
            run_dt = run_dt + timedelta(days=1)

        cleaned = re.sub(r"(?i)\b(?:ertaga|bugun|soat|da)\b", " ", text)
        cleaned = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", " ", cleaned)
        cleaned = re.sub(r"(?i)\b(?:menga|meni)?\s*(?:eslat(?:ib\s*qo'y|ib\s*qoy)?|eslatma)\b", " ", cleaned)
        cleaned = re.sub(r"(?i)\b(?:ni|deb|haqida)\b", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,-\"'")
        return schedule_reminder_sync(cleaned or "Rejalashtirilgan ish", run_dt)

    return None


def handle_task_commands(text: str) -> str | None:
    lower = text.lower().strip()

    rem_res = parse_natural_reminder(text)
    if rem_res:
        return rem_res

    if any(
        k in lower
        for k in [
            "barcha vazifani o'chir",
            "barcha vazifani ochir",
            "vazifalarni tozala",
            "vazifalarni o'chir",
            "vazifalarni ochir",
        ]
    ):
        if "barcha" in lower or "tozala" in lower or "hammasini" in lower:
            return clear_tasks_item()

    if any(k in lower for k in ["qo'sh", "qosh"]) and not lower.startswith("/"):
        task_part = text
        patterns = [
            r"(?i)\bvazifalar(?:imga|ga)?\s*(?:qo'sh|qosh)(?:ib\s*qo'y|ib\s*qoy)?\b",
            r"(?i)\bvazifalarga\b",
            r"(?i)\bvazifalarimga\b",
            r"(?i)\bvazifa\b",
            r"(?i)\b(?:qo'sh|qosh)(?:ib\s*qo'y|ib\s*qoy)?\b",
        ]
        for p in patterns:
            task_part = re.sub(p, " ", task_part)
        task_part = re.sub(r"\s+", " ", task_part).strip(" .,-\"'")
        return add_task_item(task_part)

    if any(k in lower for k in ["bajardim", "bajarildi", "o'chir", "ochir", "olib tashla", "yakunladim"]):
        m = re.search(r"(\d+)", lower)
        if m:
            return complete_task_item(int(m.group(1)))

    if any(
        k in lower
        for k in [
            "qanday vazifa",
            "ro'yxat",
            "royxat",
            "vazifalarni ko'rsat",
            "vazifalarni korsat",
            "vazifalarimni ko'rsat",
            "vazifalarimni korsat",
        ]
    ) or lower in {"vazifalar", "vazifalarim", "vazifa"}:
        return list_tasks_item()

    return None


# ==================== GEMINI MATN / AI FIKRLASH ====================

def _discover_models_sync() -> list[str]:
    models: list[str] = list(TEXT_MODELS)
    try:
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            short_name = raw_name.replace("models/", "").strip()
            if not short_name or "gemini" not in short_name.lower():
                continue
            if any(skip in short_name.lower() for skip in ["embedding", "imagen", "veo", "aqa"]):
                continue
            if short_name not in models:
                models.append(short_name)
    except Exception as e:
        print(f"[WARN] Model ro'yxatini olishda xato: {e}")
    return models


async def _get_candidate_models() -> list[str]:
    async with model_cache_lock:
        discovered = await asyncio.to_thread(_discover_models_sync)
        if cached_working_model and cached_working_model in discovered:
            discovered.remove(cached_working_model)
            discovered.insert(0, cached_working_model)
        elif cached_working_model:
            discovered.insert(0, cached_working_model)
        return discovered


def _call_gemini_sync(model_name: str, prompt: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.6,
        ),
    )
    text = getattr(resp, "text", None)
    return text.strip() if text else ""


async def ask_gemini(prompt: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    global cached_working_model
    candidates = await _get_candidate_models()
    last_error = ""

    for model_name in candidates:
        for attempt in range(2):
            try:
                result = await asyncio.to_thread(_call_gemini_sync, model_name, prompt, system_prompt)
                if result:
                    async with model_cache_lock:
                        cached_working_model = model_name
                    return result
            except Exception as e:
                last_error = str(e)
                err_low = last_error.lower()
                if "503" in err_low or "unavailable" in err_low or "429" in err_low or "resource_exhausted" in err_low:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                if "404" in err_low or "not_found" in err_low or "invalid_argument" in err_low:
                    break
                break

    short_err = last_error[:160] if last_error else "vaqtinchalik javob yo'q"
    return f"AI vaqtincha band ({short_err}). Vazifalar va eslatmalar esa darhol ishlaydi."


# ==================== RASM YARATISH VA TAHRIRLASH ====================

def _load_font(size: int):
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "arial.ttf",
    ]
    for fp in font_candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _create_styled_poster_png(prompt_text: str) -> bytes:
    w, h = 1080, 1080
    img = Image.new("RGB", (w, h), (18, 24, 42))
    draw = ImageDraw.Draw(img)

    # Rangli gradient/doiralar fon
    for i in range(h):
        r = int(18 + (i / h) * 35)
        g = int(24 + (i / h) * 55)
        b = int(42 + (i / h) * 85)
        draw.line([(0, i), (w, i)], fill=(r, g, b))

    draw.ellipse([650, -120, 1220, 450], fill=(45, 110, 210))
    draw.ellipse([-160, 680, 420, 1240], fill=(28, 155, 140))

    # Markaziy oyna
    draw.rounded_rectangle([90, 180, 990, 900], radius=36, fill=(25, 34, 58), outline=(90, 155, 255), width=3)

    title_font = _load_font(44)
    body_font = _load_font(36)
    small_font = _load_font(26)

    draw.text((140, 230), "AI STUDIO VISUAL", fill=(130, 195, 255), font=title_font)

    # Matnni qatorlarga bo'lish
    words = prompt_text.strip().split()
    lines = []
    current = ""
    for word in words:
        test = (current + " " + word).strip()
        if len(test) <= 34:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)

    y = 350
    for line in lines[:8]:
        draw.text((140, y), line, fill=(245, 248, 255), font=body_font)
        y += 56

    draw.text((140, 820), now_local().strftime("%Y-%m-%d %H:%M"), fill=(160, 180, 215), font=small_font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _generate_image_sync(prompt: str) -> bytes:
    # 1. Imagen modeli orqali urinib ko'ramiz
    for m_name in ["imagen-3.0-generate-002"]:
        try:
            res = client.models.generate_images(
                model=m_name,
                prompt=prompt,
                config=genai_types.GenerateImagesConfig(
                    number_of_images=1,
                    output_mime_type="image/png",
                    aspect_ratio="1:1",
                ),
            )
            generated = getattr(res, "generated_images", None) or []
            if generated:
                img_obj = getattr(generated[0], "image", None)
                img_bytes = getattr(img_obj, "image_bytes", None)
                if img_bytes:
                    return bytes(img_bytes)
        except Exception as e:
            print(f"[IMG GEN WARN] {m_name}: {e}")

    # 2. Zaxira: chiroyli poster/vizual yaratish
    return _create_styled_poster_png(prompt)


def _edit_image_sync(image_bytes: bytes, instruction: str) -> bytes:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    low = instruction.lower()

    if "oq-qora" in low or "gray" in low or "kulrang" in low or "b&w" in low:
        img = img.convert("L").convert("RGB")
    if "xira" in low or "blur" in low:
        img = img.filter(ImageFilter.GaussianBlur(radius=4))
    if "keskin" in low or "sharp" in low:
        img = img.filter(ImageFilter.SHARPEN)
    if "yorqin" in low or "bright" in low:
        img = ImageEnhance.Brightness(img).enhance(1.35)
    if "kontrast" in low or "contrast" in low:
        img = ImageEnhance.Contrast(img).enhance(1.35)
    if "rang" in low or "color" in low or "to'yingan" in low:
        img = ImageEnhance.Color(img).enhance(1.4)
    if "aylantir" in low or "rotate" in low:
        m = re.search(r"(\d+)", low)
        deg = int(m.group(1)) if m else 90
        img = img.rotate(-deg, expand=True)

    # Agar matn yozish so'ralgan bo'lsa yoki boshqa effekt bo'lsa, matn qo'shamiz
    m_text = re.search(r"['\"](.+?)['\"]", instruction)
    overlay_text = m_text.group(1) if m_text else ""
    if not overlay_text and any(w in low for w in ["yoz", "matn", "text", "imzo"]):
        overlay_text = re.sub(r"(?i)\b(?:rasmga|rasmni|ustiga|matn|yoz|yozib\s*qo'y|tahrirla)\b", " ", instruction)
        overlay_text = re.sub(r"\s+", " ", overlay_text).strip()

    if overlay_text:
        draw = ImageDraw.Draw(img)
        font_sz = max(24, min(img.width, img.height) // 18)
        font = _load_font(font_sz)
        pad = 24
        draw.rounded_rectangle(
            [pad, img.height - font_sz - pad * 2.4, img.width - pad, img.height - pad],
            radius=16,
            fill=(15, 20, 35),
        )
        draw.text(
            (pad * 1.8, img.height - font_sz - pad * 1.8),
            overlay_text[:60],
            fill=(255, 255, 255),
            font=font,
        )

    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


# ==================== AI VIDEO YARATISH VA TAHRIRLASH ====================

def _create_video_sync(prompt: str, source_image_bytes: bytes | None = None, duration_sec: int = 4) -> bytes:
    """
    MoviePy mavjud bo'lsa haqiqiy MP4 video (harakat/zoom/matn bilan) yasaydi,
    bo'lmasa animatsion GIF qaytaradi.
    """
    duration_sec = max(2, min(8, duration_sec))
    w, h = 720, 720

    if source_image_bytes:
        base = Image.open(io.BytesIO(source_image_bytes)).convert("RGB").resize((w, h))
    else:
        base = Image.frombytes("RGB", (w, h), _create_styled_poster_png(prompt)) if False else Image.open(
            io.BytesIO(_create_styled_poster_png(prompt))
        ).convert("RGB").resize((w, h))

    try:
        import numpy as np
        from moviepy import ImageClip, concatenate_videoclips

        frames = []
        fps = 12
        total_frames = duration_sec * fps
        font = _load_font(34)

        for idx in range(total_frames):
            t = idx / fps
            zoom = 1.0 + 0.08 * (idx / max(1, total_frames - 1))
            nw, nh = int(w * zoom), int(h * zoom)
            resized = base.resize((nw, nh))
            left = (nw - w) // 2
            top = (nh - h) // 2
            frame_img = resized.crop((left, top, left + w, top + h)).copy()

            draw = ImageDraw.Draw(frame_img)
            bar_x = int(40 + ((w - 260) * (idx / max(1, total_frames - 1))))
            draw.rounded_rectangle([40, h - 110, w - 40, h - 45], radius=14, fill=(15, 22, 40))
            draw.rounded_rectangle([46, h - 104, min(w - 46, bar_x + 180), h - 51], radius=10, fill=(65, 145, 255))
            draw.text((55, h - 155), f"{prompt[:42]} ({t:.1f}s)", fill=(255, 255, 255), font=font)
            frames.append(np.array(frame_img))

        clips = [ImageClip(fr).with_duration(1 / fps) for fr in frames]
        video = concatenate_videoclips(clips, method="compose")
        out_path = f"/tmp/ai_video_{int(time.time() * 1000)}.mp4"
        video.write_videofile(out_path, fps=fps, codec="libx264", audio=False, logger=None)
        video.close()
        with open(out_path, "rb") as f:
            data = f.read()
        try:
            os.remove(out_path)
        except Exception:
            pass
        return data

    except Exception as e:
        print(f"[VIDEO MP4 FALLBACK TO GIF] {e}")
        gif_frames = []
        for idx in range(10):
            zoom = 1.0 + 0.06 * (idx / 9)
            nw, nh = int(480 * zoom), int(480 * zoom)
            r_img = base.resize((480, 480)).resize((nw, nh))
            left, top = (nw - 480) // 2, (nh - 480) // 2
            gif_frames.append(r_img.crop((left, top, left + 480, top + 480)))
        buf = io.BytesIO()
        gif_frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=gif_frames[1:],
            duration=120,
            loop=0,
        )
        return buf.getvalue()


# ==================== BELGILANGAN ODAMLARGA AVTO-XABAR ====================

async def generate_smart_message_for_person(person: dict) -> str:
    name = person.get("name", "Do'stim")
    topic = person.get("topic", "Do'stona hol-ahvol so'rash va foydali maslahat")
    prompt = (
        f"Sen {name} ismli insonga avtomatik xabar yozyapsan.\n"
        f"Mavzu/uslub: {topic}\n"
        "Qisqa, tabiiy, samimiy va o'rinli 1-3 gaplik xabar yoz. "
        "Hech qanday kirish izohi yoki qo'shtirnoq qo'shma, faqat yuboriladigan xabar matnini yoz."
    )
    return await ask_gemini(prompt)


def list_people_text() -> str:
    people = _load_people()
    if not people:
        return (
            "Hozircha belgilangan odamlar yo'q.\n"
            "Qo'shish: `/add_person Ism 123456789 24 Dars va o'qish haqida foydali maslahat`\n"
            "(123456789 — o'sha odamning Telegram chat_id raqami, 24 — har necha soatda yozish)"
        )
    lines = []
    for p in people:
        status = "FAOL" if p.get("active", True) else "O'CHIQ"
        lines.append(
            f"#{p['id']} | {p['name']} (ID: `{p['chat_id']}`) | har {p.get('interval_hours', 24)}s | [{status}]\n"
            f"   Mavzu: {p.get('topic', '')}"
        )
    return "Avto-xabar ro'yxatidagi odamlar:\n" + "\n".join(lines)


# ==================== TELEGRAM BUYRUQLARI ====================

@dp.message(CommandStart())
async def start_handler(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        await message.answer("Kechirasiz, bu shaxsiy yordamchi bot.")
        return

    async with state_lock:
        st = _load_state()
        st["last_chat_id"] = message.chat.id
        _save_state(st)

    user_histories[uid].clear()
    await send_long_message(
        message,
        "Bot to'liq tayyor! Vazifalar, avto-eslatmalar, rasm/video yasash va belgilangan odamlarga AI avto-xabar yuborish ishlaydi.\n\n"
        "Asosiy buyruqlar:\n"
        "• /tasks — vazifalar | /reminders — eslatmalar\n"
        "• /digest 08:30 — kunlik hisobot | /remind_every 6 — vazifa eslatmasi\n"
        "• /img <matn> — rasm yasash (yoki rasm yuborib `/edit_img <matn>`)\n"
        "• /vid <matn> — video yasash (yoki rasm yuborib `/edit_vid <matn>`)\n"
        "• /add_person <Ism> <chat_id> <soat> <mavzu> — odam qo'shish\n"
        "• /people — odamlar ro'yxati | /del_person <id> — o'chirish\n"
        "• /send_now <id> — hozir AI xabar yuborish\n"
        "• /help — batafsil qo'llanma",
    )


@dp.message(Command("help"))
async def help_handler(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return
    await send_long_message(
        message,
        "Qo'llanma:\n"
        "1. Vazifa/Eslatma: `Ertaga 09:00 da darsga borishni eslat`, `Vazifalar`, `1-vazifani bajardim`\n"
        "2. Rasm: `/img Kelajakdagi shahar, neon chiroqlar` yoki rasm yuborib `/edit_img oq-qora va kontrast`\n"
        "3. Video: `/vid Kosmosda uchayotgan raketa` yoki rasm yuborib `/edit_vid Yangi boshlanish`\n"
        "4. Odamga avto-xabar: `/add_person Baxtiyor 123456789 24 Motivatsiya va foydali maslahat`\n"
        "   (Eslatma: odam avval botga /start bosgan bo'lishi kerak, aks holda Telegram botga yozishga ruxsat bermaydi.)",
    )


@dp.message(Command("tasks"))
async def tasks_cmd(message: types.Message):
    if not is_authorized(message.from_user.id if message.from_user else 0):
        return
    await send_long_message(message, list_tasks_item())


@dp.message(Command("clear"))
async def clear_cmd(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return
    user_histories[uid].clear()
    await message.answer("Suhbat xotirasi tozalandi.")


@dp.message(Command("reminders"))
async def reminders_cmd(message: types.Message):
    if not is_authorized(message.from_user.id if message.from_user else 0):
        return
    await send_long_message(message, list_reminders_text())


@dp.message(Command("del_rem"))
async def del_rem_cmd(message: types.Message):
    if not is_authorized(message.from_user.id if message.from_user else 0):
        return
    parts = (message.text or "").split()
    if len(parts) < 2 or not parts[1].isdigit():
        await message.answer("Foydalanish: `/del_rem 1`")
        return
    async with state_lock:
        res = cancel_reminder_text(int(parts[1]))
    await message.answer(res)


@dp.message(Command("digest"))
async def digest_cmd(message: types.Message):
    if not is_authorized(message.from_user.id if message.from_user else 0):
        return
    parts = (message.text or "").split()
    if len(parts) < 2 or not _parse_time_str(parts[1]):
        await message.answer("Format: `/digest 08:30`")
        return
    hh, mm = _parse_time_str(parts[1])
    fmt = f"{hh:02d}:{mm:02d}"
    async with state_lock:
        st = _load_state()
        st["last_chat_id"] = message.chat.id
        st["daily_digest_time"] = fmt
        _save_state(st)
    await message.answer(f"Kunlik avto-xabar vaqti {fmt} ga o'rnatildi.")


@dp.message(Command("remind_every"))
async def remind_every_cmd(message: types.Message):
    if not is_authorized(message.from_user.id if message.from_user else 0):
        return
    parts = (message.text or "").split()
    if len(parts) < 2 or not parts[1].isdigit():
        await message.answer("Format: `/remind_every 6` (0 = o'chirish)")
        return
    hours = int(parts[1])
    async with state_lock:
        st = _load_state()
        st["last_chat_id"] = message.chat.id
        st["pending_nudge_hours"] = hours
        st["last_nudge_ts"] = now_local().timestamp()
        _save_state(st)
    await message.answer("O'chirildi." if hours == 0 else f"Har {hours} soatda bajarilmagan vazifalarni eslataman.")


@dp.message(Command("add_person"))
async def add_person_cmd(message: types.Message):
    if not is_authorized(message.from_user.id if message.from_user else 0):
        return
    raw = (message.text or "").replace("/add_person", "", 1).strip()
    m = re.match(r"^(\S+)\s+(-?\d+)\s+(\d+)\s*(.*)$", raw)
    if not m:
        await message.answer(
            "Format:\n`/add_person Ism 123456789 24 Do'stona hol-ahvol va foydali maslahat`"
        )
        return
    name, chat_id_str, hours_str, topic = m.group(1), m.group(2), m.group(3), m.group(4).strip()
    hours = max(1, int(hours_str))
    async with state_lock:
        people = _load_people()
        next_id = max([p.get("id", 0) for p in people], default=0) + 1
        people.append(
            {
                "id": next_id,
                "name": name,
                "chat_id": int(chat_id_str),
                "topic": topic or "Do'stona hol-ahvol so'rash va foydali maslahat",
                "interval_hours": hours,
                "last_sent_ts": 0.0,
                "active": True,
            }
        )
        _save_people(people)
    await message.answer(f"Qo'shildi #{next_id}: {name} (`{chat_id_str}`), har {hours} soatda AI xabar yuboriladi.")


@dp.message(Command("people"))
async def people_cmd(message: types.Message):
    if not is_authorized(message.from_user.id if message.from_user else 0):
        return
    await send_long_message(message, list_people_text())


@dp.message(Command("del_person"))
async def del_person_cmd(message: types.Message):
    if not is_authorized(message.from_user.id if message.from_user else 0):
        return
    parts = (message.text or "").split()
    if len(parts) < 2 or not parts[1].isdigit():
        await message.answer("Format: `/del_person 1`")
        return
    pid = int(parts[1])
    async with state_lock:
        people = _load_people()
        new_people = [p for p in people if p.get("id") != pid]
        _save_people(new_people)
    await message.answer(f"#{pid} o'chirildi." if len(new_people) < len(people) else f"#{pid} topilmadi.")


@dp.message(Command("send_now"))
async def send_now_cmd(message: types.Message):
    if not is_authorized(message.from_user.id if message.from_user else 0):
        return
    parts = (message.text or "").split()
    if len(parts) < 2 or not parts[1].isdigit():
        await message.answer("Format: `/send_now 1`")
        return
    pid = int(parts[1])
    people = _load_people()
    target = next((p for p in people if p.get("id") == pid), None)
    if not target:
        await message.answer(f"#{pid} odam topilmadi.")
        return

    await bot.send_chat_action(chat_id=message.chat.id, action="typing")
    ai_msg = await generate_smart_message_for_person(target)
    try:
        await send_to_chat(int(target["chat_id"]), ai_msg)
        async with state_lock:
            ps = _load_people()
            for item in ps:
                if item.get("id") == pid:
                    item["last_sent_ts"] = now_local().timestamp()
            _save_people(ps)
        await message.answer(f"{target['name']} ga yuborildi:\n\n{ai_msg}")
    except Exception as e:
        await message.answer(f"Yuborilmadi ({target['name']} botga /start bosmagan bo'lishi mumkin): {str(e)[:180]}")


@dp.message(Command("img"))
async def img_cmd(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return
    prompt = (message.text or "").replace("/img", "", 1).strip()
    if not prompt:
        await message.answer("Format: `/img Zamonaviy dasturchi ish stoli, neon chiroqlar`")
        return
    await bot.send_chat_action(chat_id=message.chat.id, action="upload_photo")
    img_bytes = await asyncio.to_thread(_generate_image_sync, prompt)
    last_photo_bytes[uid] = img_bytes
    await message.answer_photo(
        BufferedInputFile(img_bytes, filename="ai_image.png"),
        caption=f"Tayyor: {prompt[:120]}",
    )


@dp.message(Command("edit_img"))
async def edit_img_cmd(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return
    instruction = (message.text or "").replace("/edit_img", "", 1).strip() or "kontrast va keskin"
    src = last_photo_bytes.get(uid)
    if not src:
        await message.answer("Avval botga bitta rasm yuboring yoki `/img ...` bilan rasm yarating.")
        return
    await bot.send_chat_action(chat_id=message.chat.id, action="upload_photo")
    edited = await asyncio.to_thread(_edit_image_sync, src, instruction)
    last_photo_bytes[uid] = edited
    await message.answer_photo(
        BufferedInputFile(edited, filename="edited_image.png"),
        caption=f"Tahrirlandi: {instruction[:120]}",
    )


@dp.message(Command("vid"))
async def vid_cmd(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return
    prompt = (message.text or "").replace("/vid", "", 1).strip() or "AI animatsiya"
    await bot.send_chat_action(chat_id=message.chat.id, action="upload_video")
    vid_bytes = await asyncio.to_thread(_create_video_sync, prompt, None, 4)
    is_mp4 = vid_bytes[:12].find(b"ftyp") != -1
    if is_mp4:
        await message.answer_video(BufferedInputFile(vid_bytes, filename="ai_video.mp4"), caption=prompt[:120])
    else:
        await message.answer_animation(BufferedInputFile(vid_bytes, filename="ai_video.gif"), caption=prompt[:120])


@dp.message(Command("edit_vid"))
async def edit_vid_cmd(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return
    prompt = (message.text or "").replace("/edit_vid", "", 1).strip() or "Harakatli klip"
    src = last_photo_bytes.get(uid)
    await bot.send_chat_action(chat_id=message.chat.id, action="upload_video")
    vid_bytes = await asyncio.to_thread(_create_video_sync, prompt, src, 4)
    is_mp4 = vid_bytes[:12].find(b"ftyp") != -1
    if is_mp4:
        await message.answer_video(BufferedInputFile(vid_bytes, filename="edited_video.mp4"), caption=prompt[:120])
    else:
        await message.answer_animation(BufferedInputFile(vid_bytes, filename="edited_video.gif"), caption=prompt[:120])


@dp.message(F.photo)
async def photo_handler(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return
    largest = message.photo[-1]
    buf = io.BytesIO()
    await bot.download(largest, destination=buf)
    raw_bytes = buf.getvalue()
    last_photo_bytes[uid] = raw_bytes

    cap = (message.caption or "").strip()
    if cap:
        await bot.send_chat_action(chat_id=message.chat.id, action="upload_photo")
        edited = await asyncio.to_thread(_edit_image_sync, raw_bytes, cap)
        last_photo_bytes[uid] = edited
        await message.answer_photo(
            BufferedInputFile(edited, filename="edited_photo.png"),
            caption=f"Rasm tahrirlandi: {cap[:100]}",
        )
    else:
        await message.answer(
            "Rasm saqlandi! Tahrirlash uchun `/edit_img oq-qora` yoki `/edit_img 'Salom!'` deb yozing, "
            "video qilish uchun `/edit_vid Yangi lavha` deb yozing."
        )


@dp.message()
async def handle_message(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return

    if not message.text:
        await message.answer("Hozircha matnli xabar va rasmlar bilan ishlayman.")
        return

    async with state_lock:
        st = _load_state()
        if st.get("last_chat_id") != message.chat.id:
            st["last_chat_id"] = message.chat.id
            _save_state(st)

    user_text = message.text.strip()
    if not user_text:
        return

    lower = user_text.lower()

    # Tabiiy til orqali rasm yoki video yasash
    if any(k in lower for k in ["rasm chiz", "rasm yasab", "rasm yarat", "poster yas"]):
        await bot.send_chat_action(chat_id=message.chat.id, action="upload_photo")
        img_bytes = await asyncio.to_thread(_generate_image_sync, user_text)
        last_photo_bytes[uid] = img_bytes
        await message.answer_photo(BufferedInputFile(img_bytes, filename="ai_image.png"), caption=user_text[:120])
        return

    if any(k in lower for k in ["video yasab", "video yarat", "rolik yas"]):
        await bot.send_chat_action(chat_id=message.chat.id, action="upload_video")
        vid_bytes = await asyncio.to_thread(_create_video_sync, user_text, last_photo_bytes.get(uid), 4)
        is_mp4 = vid_bytes[:12].find(b"ftyp") != -1
        if is_mp4:
            await message.answer_video(BufferedInputFile(vid_bytes, filename="ai_video.mp4"), caption=user_text[:120])
        else:
            await message.answer_animation(BufferedInputFile(vid_bytes, filename="ai_video.gif"), caption=user_text[:120])
        return

    try:
        await bot.send_chat_action(chat_id=message.chat.id, action="typing")
    except Exception:
        pass
async with state_lock:
        task_reply = handle_task_commands(user_text)

    if task_reply:
        user_histories[uid].append(f"Foydalanuvchi: {user_text}")
        user_histories[uid].append(f"Yordamchi: {task_reply}")
        await send_long_message(message, task_reply)
        return

    user_histories[uid].append(f"Foydalanuvchi: {user_text}")
    context_prompt = "\n".join(user_histories[uid])
    ai_reply = await ask_gemini(context_prompt)

    user_histories[uid].append(f"Yordamchi: {ai_reply}")
    await send_long_message(message, ai_reply)


# ==================== FON REJASI (AVTO-XABARLAR) ====================

async def scheduler_loop():
    await asyncio.sleep(5)
    while True:
        try:
            now = now_local()
            now_str = now.strftime("%Y-%m-%d %H:%M")
            today_str = now.strftime("%Y-%m-%d")
            hhmm_str = now.strftime("%H:%M")
            now_ts = now.timestamp()

            owner_messages: list[str] = []
            people_to_notify: list[tuple[dict, str]] = []

            async with state_lock:
                st = _load_state()
                st_changed = False

                # 1. Rejalashtirilgan eslatmalar
                for rem in st["reminders"]:
                    if not rem.get("sent") and rem.get("run_at", "") <= now_str:
                        rem["sent"] = True
                        st_changed = True
                        owner_messages.append(f"⏰ Avto-eslatma: {rem.get('text', '')}")

                # 2. Kunlik avtomatik xabar
                digest_time = st.get("daily_digest_time", "08:30")
                if hhmm_str == digest_time and st.get("last_digest_date") != today_str:
                    st["last_digest_date"] = today_str
                    st_changed = True
                    tasks = _load_tasks()
                    if tasks:
                        t_lines = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(tasks))
                        owner_messages.append(f"☀️ Xayrli kun! Bugungi vazifalaringiz ({today_str}):\n{t_lines}")
                    else:
                        owner_messages.append(f"☀️ Xayrli kun ({today_str})! Bugun uchun yangi vazifa qo'shamizmi?")

                # 3. Bajarilmagan vazifalar bo'yicha davriy eslatma
                nudge_hours = int(st.get("pending_nudge_hours", 0) or 0)
                last_nudge = float(st.get("last_nudge_ts", 0.0) or 0.0)
                if nudge_hours > 0:
                    tasks = _load_tasks()
                    if tasks and (now_ts - last_nudge) >= nudge_hours * 3600:
                        st["last_nudge_ts"] = now_ts
                        st_changed = True
                        t_lines = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(tasks))
                        owner_messages.append(f"📌 Bajarilmagan vazifalar ({len(tasks)} ta):\n{t_lines}")

                if st_changed:
                    _save_state(st)

                target_owner = st.get("last_chat_id") or (ALLOWED_USER_ID if ALLOWED_USER_ID != 0 else None)

                # 4. Belgilangan odamlarga AI o'zi fikrlab xabar yuborish
                people = _load_people()
                due_people = []
                for p in people:
                    if not p.get("active", True):
                        continue
                    interval_h = max(1, int(p.get("interval_hours", 24) or 24))
                    last_s = float(p.get("last_sent_ts", 0.0) or 0.0)
                    if (now_ts - last_s) >= interval_h * 3600:
                        due_people.append(p)

            for p in due_people:
                msg = await generate_smart_message_for_person(p)
                people_to_notify.append((p, msg))

            if people_to_notify:
                async with state_lock:
                    ps = _load_people()
                    sent_ids = {item[0]["id"] for item in people_to_notify}
                    for item in ps:
                        if item.get("id") in sent_ids:
                            item["last_sent_ts"] = now_ts
                    _save_people(ps)

            if target_owner and owner_messages:
                for m in owner_messages:
                    try:
                        await send_to_chat(int(target_owner), m)
                    except Exception as e:
                        print(f"[OWNER SEND ERROR] {e}")

            for p, msg in people_to_notify:
                try:
                    await send_to_chat(int(p["chat_id"]), msg)
                except Exception as e:
                    print(f"[PERSON SEND ERROR {p.get('name')}]: {e}")

        except Exception as e:
            print(f"[SCHEDULER ERROR] {e}")

        await asyncio.sleep(20)


async def keep_alive_loop():
    if not RENDER_EXTERNAL_URL:
        return
    url = RENDER_EXTERNAL_URL.rstrip("/") + "/"
    await asyncio.sleep(60)
    while True:
        try:
            async with ClientSession() as session:
                async with session.get(url, timeout=15) as resp:
                    await resp.text()
        except Exception:
            pass
        await asyncio.sleep(600)


async def health_check(request):
    return web.Response(text="Personal AI Agent ishlayapti!")


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", health_check)
    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.getenv("PORT", 8080))
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    print(f"[INFO] Web server {port}-portda ishga tushdi.")


async def polling_loop():
    while True:
        try:
            await bot.delete_webhook(drop_pending_updates=True)
            print("[INFO] Telegram polling boshlandi.")
            await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"[ERROR] Polling uzildi, 3 soniyadan keyin qayta ulanadi: {e}")
            await asyncio.sleep(3)


async def main():
    await start_web_server()
    asyncio.create_task(scheduler_loop())
    asyncio.create_task(keep_alive_loop())
    await polling_loop()


if __name__ == "__main__":
    asyncio.run(main())
