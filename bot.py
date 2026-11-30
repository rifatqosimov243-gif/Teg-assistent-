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
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID", "0"))
RENDER_EXTERNAL_URL = os.getenv("RENDER_EXTERNAL_URL", "").strip()
TZ_NAME = os.getenv("TZ_NAME", "Asia/Tashkent").strip() or "Asia/Tashkent"

if not TELEGRAM_TOKEN or not GEMINI_API_KEY:
    raise RuntimeError("TELEGRAM_TOKEN va GEMINI_API_KEY environment variable'lari o'rnatilishi shart!")

try:
    TZ = ZoneInfo(TZ_NAME)
except Exception:
    TZ = ZoneInfo("Asia/Tashkent")

TEXT_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
IMAGE_MODELS = ["gemini-2.5-flash-image", "gemini-3.1-flash-lite-image"]

TASKS_FILE = "tasks.json"
STATE_FILE = "reminders.json"
PEOPLE_FILE = "contacts.json"
MAX_TG_LEN = 4000
MAX_STORED_PHOTOS = 20

SYSTEM_PROMPT = """
Sen foydalanuvchining kuchli, aqlli va ishonchli shaxsiy AI yordamchisisisan.
Qoidalar:
- Qisqa, lo'nda, aniq, foydali va do'stona uslubda javob ber.
- Keraksiz kirish gaplarsiz darhol aniq javob yoki tayyor natija ber.
- Hech qachon ichki kod, JSON yoki texnik ma'lumotni foydalanuvchiga chiqarma.
- Asosiy til: O'zbek tili.
"""


class AIIntent(BaseModel):
    action: str  # "chat" | "add_task" | "list_tasks" | "done_task" | "clear_tasks" | "add_reminder" | "list_reminders" | "generate_image" | "edit_last_image"
    reply: str = ""
    task_text: str = ""
    task_number: int = 0
    reminder_text: str = ""
    delay_minutes: int = 0
    run_at: str = ""  # "YYYY-MM-DD HH:MM"
    image_prompt: str = ""


client = genai.Client(api_key=GEMINI_API_KEY)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

histories: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=16))
last_photos: dict[int, bytes] = {}
cached_text_model: str | None = None
cached_image_model: str | None = None
lock = asyncio.Lock()


def now_local() -> datetime:
    return datetime.now(TZ)


def is_allowed(uid: int | None) -> bool:
    return ALLOWED_USER_ID == 0 or uid == ALLOWED_USER_ID


def load_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: str, data):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def store_user_photo(uid: int, data: bytes):
    if uid in last_photos:
        del last_photos[uid]
    last_photos[uid] = data
    while len(last_photos) > MAX_STORED_PHOTOS:
        oldest_key = next(iter(last_photos))
        del last_photos[oldest_key]


def get_state() -> dict:
    base = {
        "chat_id": ALLOWED_USER_ID if ALLOWED_USER_ID != 0 else None,
        "digest": "08:30",
        "last_digest": "",
        "nudge_hours": 6,
        "last_nudge": 0.0,
        "reminders": [],
    }
    data = load_json(STATE_FILE, {})
    if isinstance(data, dict):
        base.update(data)
        if not isinstance(base.get("reminders"), list):
            base["reminders"] = []
    return base


async def send_safe_text(chat_id: int, text: str):
    content = (text or "Bajarildi.").strip()
    if len(content) <= MAX_TG_LEN:
        await bot.send_message(chat_id=chat_id, text=content)
        return
    while len(content) > MAX_TG_LEN:
        split_idx = content.rfind("\n", 0, MAX_TG_LEN)
        if split_idx < MAX_TG_LEN // 2:
            split_idx = MAX_TG_LEN
        part = content[:split_idx].strip()
        if part:
            await bot.send_message(chat_id=chat_id, text=part)
        content = content[split_idx:].strip()
    if content:
        await bot.send_message(chat_id=chat_id, text=content)


async def reply_safe(message: types.Message, text: str):
    await send_safe_text(message.chat.id, text)


def add_task(task_text: str) -> str:
    cleaned = re.sub(r"\s+", " ", task_text).strip(" .,-\"'`")
    if not cleaned:
        return "Qanday vazifa qo'shishni yozing."
    tasks = load_json(TASKS_FILE, [])
    if not isinstance(tasks, list):
        tasks = []
    tasks.append(cleaned)
    save_json(TASKS_FILE, tasks)
    return f"Vazifa qo'shildi ({len(tasks)}-vazifa): {cleaned}"


def list_tasks() -> str:
    tasks = load_json(TASKS_FILE, [])
    if not tasks:
        return "Hozircha vazifalar ro'yxati bo'sh."
    return "Vazifalaringiz:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(tasks))


def remove_or_complete_task(num: int) -> str:
    tasks = load_json(TASKS_FILE, [])
    if not tasks:
        return "Hozircha vazifalar ro'yxati bo'sh."
    if 1 <= num <= len(tasks):
        done = tasks.pop(num - 1)
        save_json(TASKS_FILE, tasks)
        return f"Bajarildi va o'chirildi: {done}"
    return f"{num}-raqamli vazifa topilmadi."


def clear_tasks() -> str:
    save_json(TASKS_FILE, [])
    return "Barcha vazifalar tozalandi."


def add_reminder_at(text: str, run_dt: datetime) -> str:
    st = get_state()
    reminders = st["reminders"]
    rid = max([int(r.get("id", 0)) for r in reminders], default=0) + 1
    stamp = run_dt.strftime("%Y-%m-%d %H:%M")
    reminders.append({"id": rid, "text": text.strip() or "Eslatma", "run_at": stamp, "sent": False})
    save_json(STATE_FILE, st)
    return f"Eslatma #{rid} saqlandi ({stamp}): {text.strip() or 'Eslatma'}"


def list_reminders() -> str:
    st = get_state()
    active = [r for r in st["reminders"] if not r.get("sent")]
    if not active:
        return (
            "Faol eslatmalar yo'q.\n"
            f"Kunlik hisobot: {st.get('digest', '08:30')} (`/digest 08:30`)\n"
            f"Vazifa eslatmasi: har {st.get('nudge_hours', 6)} soatda (`/remind_every 6`)"
        )
    return "Faol eslatmalar:\n" + "\n".join(f"#{r['id']} | {r['run_at']} — {r['text']}" for r in active)
    def _discover_text_models() -> list[str]:
    found = list(TEXT_MODELS)
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "").strip()
            low = name.lower()
            if not name or "gemini" not in low or "image" in low:
                continue
            if any(skip in low for skip in ["embedding", "imagen", "veo", "aqa", "tts"]):
                continue
            if name not in found:
                found.append(name)
    except Exception:
        pass
    return found


def _call_text_sync(model_name: str, contents, sys_prompt: str, schema=None):
    cfg_kwargs = {
        "system_instruction": sys_prompt,
        "temperature": 0.45 if schema else 0.55,
    }
    if schema is not None:
        cfg_kwargs["response_mime_type"] = "application/json"
        cfg_kwargs["response_schema"] = schema

    resp = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=genai_types.GenerateContentConfig(**cfg_kwargs),
    )
    if schema is not None and getattr(resp, "parsed", None) is not None:
        return resp.parsed
    txt = getattr(resp, "text", None)
    return txt.strip() if txt else ""


async def ask_gemini(prompt: str, sys_prompt: str = SYSTEM_PROMPT, image_bytes: bytes | None = None) -> str:
    global cached_text_model
    candidates = await asyncio.to_thread(_discover_text_models)
    if cached_text_model:
        if cached_text_model in candidates:
            candidates.remove(cached_text_model)
        candidates.insert(0, cached_text_model)

    contents = (
        [genai_types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"), prompt]
        if image_bytes
        else prompt
    )

    last_err = ""
    for m_name in candidates:
        for attempt in range(2):
            try:
                out = await asyncio.to_thread(_call_text_sync, m_name, contents, sys_prompt, None)
                if isinstance(out, str) and out:
                    cached_text_model = m_name
                    return out
            except Exception as e:
                last_err = str(e)
                s = last_err.lower()
                if "503" in s or "unavailable" in s or "429" in s or "resource_exhausted" in s:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                break

    detail = f" ({last_err[:120]})" if last_err else ""
    return f"AI modeli hozir vaqtincha javob bera olmadi{detail}."


async def detect_intent_with_ai(user_text: str, history_text: str, has_last_photo: bool) -> AIIntent:
    global cached_text_model
    candidates = await asyncio.to_thread(_discover_text_models)
    if cached_text_model:
        if cached_text_model in candidates:
            candidates.remove(cached_text_model)
        candidates.insert(0, cached_text_model)

    now_str = now_local().strftime("%Y-%m-%d %H:%M")
    router_prompt = (
        f"Hozirgi mahalliy vaqt: {now_str}\n"
        f"Oxirgi rasm mavjudmi: {'ha' if has_last_photo else 'yoq'}\n"
        f"Oxirgi suhbat:\n{history_text}\n\n"
        f"Foydalanuvchi xabari: {user_text}\n\n"
        "Foydalanuvchi niyatini aniqlab, faqat mos actionni tanla:\n"
        "- oddiy savol, suhbat, hisob-kitob yoki maslahat -> action='chat', javobni 'reply' ga yoz.\n"
        "- vazifa qo'shish -> action='add_task', 'task_text' ga vazifa matnini yoz.\n"
        "- vazifalar ro'yxatini ko'rish -> action='list_tasks'.\n"
        "- vazifani bajarilgan/o'chirilgan deb belgilash -> action='done_task', 'task_number' ga raqamni yoz.\n"
        "- barcha vazifani tozalash -> action='clear_tasks'.\n"
        "- eslatma qo'yish -> action='add_reminder', 'reminder_text' ga eslatma matnini yoz; "
        "agar necha daqiqa/soatdan keyin bo'lsa 'delay_minutes' ni daqiqada ko'rsat, aks holda 'run_at' ni 'YYYY-MM-DD HH:MM' formatda yoz.\n"
        "- faol eslatmalarni ko'rish -> action='list_reminders'.\n"
        "- yangi rasm chizib berish so'ralsa -> action='generate_image', 'image_prompt' ga inglizcha aniq rasm prompti yoz.\n"
        "- avvalgi rasmga biror narsa qo'shish yoki rasmni o'zgartirish so'ralsa -> action='edit_last_image', 'image_prompt' ga o'zgartirish tavsifini yoz."
    )

    for m_name in candidates:
        try:
            parsed = await asyncio.to_thread(_call_text_sync, m_name, router_prompt, SYSTEM_PROMPT, AIIntent)
            if isinstance(parsed, AIIntent):
                cached_text_model = m_name
                return parsed
        except Exception:
            continue

    fallback_reply = await ask_gemini(f"{history_text}\nFoydalanuvchi: {user_text}".strip())
    return AIIntent(action="chat", reply=fallback_reply)


def _get_font(size: int):
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _detect_mime(img_bytes: bytes) -> str:
    if img_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if img_bytes.startswith(b"RIFF") and b"WEBP" in img_bytes[:16]:
        return "image/webp"
    return "image/jpeg"


def _make_fallback_card(title_text: str) -> bytes:
    w, h = 900, 900
    img = Image.new("RGB", (w, h), (20, 28, 48))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([60, 140, 840, 760], radius=32, fill=(30, 42, 70), outline=(90, 160, 255), width=3)
    draw.text((100, 190), "AI STUDIO", fill=(130, 195, 255), font=_get_font(40))
    words = title_text.strip().split()
    lines, cur = [], ""
    for wd in words:
        cand = (cur + " " + wd).strip()
        if len(cand) <= 32:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    y = 290
    for ln in lines[:8]:
        draw.text((100, y), ln, fill=(245, 248, 255), font=_get_font(30))
        y += 48
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _extract_image_bytes(resp) -> bytes | None:
    for cand in getattr(resp, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None) if inline else None
            if data:
                return bytes(data) if not isinstance(data, bytes) else data
    return None


def _build_edit_instruction(user_prompt: str) -> str:
    return (
        f"Edit this exact photo according to the user's request: {user_prompt}. "
        "Keep the original environment, road, lighting, and perspective realistic and consistent "
        "with the scene, and naturally integrate any requested object or change."
    )


def generate_or_edit_image_sync(prompt: str, src_bytes: bytes | None = None) -> tuple[bytes, str | None]:
    global cached_image_model
    models = list(IMAGE_MODELS)
    if cached_image_model:
        if cached_image_model in models:
            models.remove(cached_image_model)
        models.insert(0, cached_image_model)

    contents = (
        [genai_types.Part.from_bytes(data=src_bytes, mime_type=_detect_mime(src_bytes)), _build_edit_instruction(prompt)]
        if src_bytes
        else prompt
    )

    last_err = ""
    for m_name in models:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=m_name,
                    contents=contents,
                    config=genai_types.GenerateContentConfig(response_modalities=["IMAGE"]),
                )
                img_bytes = _extract_image_bytes(resp)
                if img_bytes:
                    cached_image_model = m_name
                    return img_bytes, None
                last_err = "Model rasm qaytarmadi"
            except Exception as e:
                last_err = str(e)
                s = last_err.lower()
                if "503" in s or "unavailable" in s or "429" in s or "resource_exhausted" in s:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                break

    return _make_fallback_card(prompt), f"Rasm generatsiyada zaxira karta chiqdi ({last_err[:100]})."
    @dp.message(CommandStart())
async def cmd_start(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if not is_allowed(uid):
        return
    async with lock:
        st = get_state()
        st["chat_id"] = m.chat.id
        save_json(STATE_FILE, st)
    histories[uid].clear()
    await reply_safe(
        m,
        "Bot tayyor! Barcha funksiyalar Gemini AI bilan ishlaydi.\n\n"
        "• Savol, suhbat, hisob-kitob: oddiy matn yozing\n"
        "• Vazifa va eslatma: masalan, `Ertaga 09:00 da darsga borishni vazifalarga qo'sh` yoki `15 daqiqadan keyin eslat`\n"
        "• Rasm yaratish / o'zgartirish: rasm yuborib tagiga matn yozing (masalan: `Rasmga kobalt moshinasini joylab yasab ber`) yoki `/img matn`\n"
        "• Hisobot va avto-xabar: `/digest 08:30`, `/remind_every 6`, `/add_person Ism chat_id soat Mavzu`, `/people`, `/send_now id`",
    )


@dp.message(Command("tasks"))
async def cmd_tasks(m: types.Message):
    if is_allowed(m.from_user.id if m.from_user else 0):
        await reply_safe(m, list_tasks())


@dp.message(Command("clear"))
async def cmd_clear(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if is_allowed(uid):
        histories[uid].clear()
        await m.answer("Suhbat xotirasi tozalandi.")


@dp.message(Command("reminders"))
async def cmd_reminders(m: types.Message):
    if is_allowed(m.from_user.id if m.from_user else 0):
        await reply_safe(m, list_reminders())


@dp.message(Command("digest"))
async def cmd_digest(m: types.Message):
    if not is_allowed(m.from_user.id if m.from_user else 0):
        return
    parts = (m.text or "").split()
    if len(parts) < 2 or not re.match(r"^([01]?\d|2[0-3]):([0-5]\d)$", parts[1]):
        await m.answer("Format: `/digest 08:30`")
        return
    hh, mm = map(int, parts[1].split(":"))
    fmt = f"{hh:02d}:{mm:02d}"
    async with lock:
        st = get_state()
        st["chat_id"] = m.chat.id
        st["digest"] = fmt
        save_json(STATE_FILE, st)
    await m.answer(f"Kunlik avto-xabar vaqti {fmt} ga o'rnatildi.")


@dp.message(Command("remind_every"))
async def cmd_remind_every(m: types.Message):
    if not is_allowed(m.from_user.id if m.from_user else 0):
        return
    parts = (m.text or "").split()
    if len(parts) < 2 or not parts[1].isdigit():
        await m.answer("Format: `/remind_every 6` (0 = o'chirish)")
        return
    hrs = int(parts[1])
    async with lock:
        st = get_state()
        st["chat_id"] = m.chat.id
        st["nudge_hours"] = hrs
        st["last_nudge"] = now_local().timestamp()
        save_json(STATE_FILE, st)
    await m.answer("Davriy eslatma o'chirildi." if hrs == 0 else f"Har {hrs} soatda bajarilmagan vazifalarni eslataman.")


@dp.message(Command("add_person"))
async def cmd_add_person(m: types.Message):
    if not is_allowed(m.from_user.id if m.from_user else 0):
        return
    raw = (m.text or "").replace("/add_person", "", 1).strip()
    mt = re.match(r"^(\S+)\s+(-?\d+)\s+(\d+)\s*(.*)$", raw)
    if not mt:
        await m.answer("Format: `/add_person Baxtiyor 123456789 24 Dars bo'yicha motivatsiya`")
        return
    async with lock:
        people = load_json(PEOPLE_FILE, [])
        if not isinstance(people, list):
            people = []
        pid = max([int(p.get("id", 0)) for p in people], default=0) + 1
        people.append({
            "id": pid,
            "name": mt.group(1),
            "chat_id": int(mt.group(2)),
            "hours": max(1, int(mt.group(3))),
            "topic": mt.group(4).strip() or "Do'stona hol-ahvol so'rash",
            "last_sent": 0.0,
        })
        save_json(PEOPLE_FILE, people)
    await m.answer(f"Qo'shildi #{pid}: {mt.group(1)} (`{mt.group(2)}`), har {max(1, int(mt.group(3)))}s.")


@dp.message(Command("people"))
async def cmd_people(m: types.Message):
    if not is_allowed(m.from_user.id if m.from_user else 0):
        return
    people = load_json(PEOPLE_FILE, [])
    if not people:
        await m.answer("Odamlarga avto-xabar ro'yxati bo'sh.")
        return
    await reply_safe(
        m,
        "Odamlarga avto-xabar ro'yxati:\n"
        + "\n".join(f"#{p['id']} | {p['name']} (`{p['chat_id']}`) | har {p['hours']}s — {p['topic']}" for p in people),
    )


@dp.message(Command("del_person"))
async def cmd_del_person(m: types.Message):
    if not is_allowed(m.from_user.id if m.from_user else 0):
        return
    parts = (m.text or "").split()
    if len(parts) < 2 or not parts[1].isdigit():
        await m.answer("Format: `/del_person 1`")
        return
    pid = int(parts[1])
    async with lock:
        people = load_json(PEOPLE_FILE, [])
        updated = [p for p in people if p.get("id") != pid]
        save_json(PEOPLE_FILE, updated)
    await m.answer(f"#{pid} o'chirildi." if len(updated) < len(people) else f"#{pid} topilmadi.")


@dp.message(Command("send_now"))
async def cmd_send_now(m: types.Message):
    if not is_allowed(m.from_user.id if m.from_user else 0):
        return
    parts = (m.text or "").split()
    if len(parts) < 2 or not parts[1].isdigit():
        await m.answer("Format: `/send_now 1`")
        return
    pid = int(parts[1])
    people = load_json(PEOPLE_FILE, [])
    person = next((p for p in people if p.get("id") == pid), None)
    if not person:
        await m.answer(f"#{pid} topilmadi.")
        return
    msg = await ask_gemini(
        f"{person['name']} ismli insonga qisqa, tabiiy va samimiy xabar yoz. Mavzu: {person['topic']}. Faqat xabar matnini yoz."
    )
    try:
        await bot.send_message(int(person["chat_id"]), msg)
        async with lock:
            ps = load_json(PEOPLE_FILE, [])
            for item in ps:
                if item.get("id") == pid:
                    item["last_sent"] = now_local().timestamp()
            save_json(PEOPLE_FILE, ps)
        await m.answer(f"{person['name']} ga yuborildi:\n\n{msg}")
    except Exception as e:
        await m.answer(f"Yuborilmadi: {str(e)[:150]}")


@dp.message(Command("img"))
async def cmd_img(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if not is_allowed(uid):
        return
    prompt = (m.text or "").replace("/img", "", 1).strip()
    if not prompt:
        await m.answer("Format: `/img oq Cobalt mashinasi tuproq yo'lda`")
        return
    await bot.send_chat_action(chat_id=m.chat.id, action="upload_photo")
    img_bytes, warn = await asyncio.to_thread(generate_or_edit_image_sync, prompt, None)
    store_user_photo(uid, img_bytes)
    await m.answer_photo(BufferedInputFile(img_bytes, filename="generated.png"), caption=(warn or prompt)[:200])


@dp.message(F.photo)
async def on_photo(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if not is_allowed(uid):
        return
    buf = io.BytesIO()
    await bot.download(m.photo[-1], destination=buf)
    raw = buf.getvalue()
    store_user_photo(uid, raw)

    cap = (m.caption or "").strip()
    if cap:
        await bot.send_chat_action(chat_id=m.chat.id, action="upload_photo")
        edited, warn = await asyncio.to_thread(generate_or_edit_image_sync, cap, raw)
        store_user_photo(uid, edited)
        await m.answer_photo(BufferedInputFile(edited, filename="edited.png"), caption=(warn or cap)[:200])
    else:
        await m.answer("Rasm saqlandi! Rasm tagiga izoh yozib yuboring (masalan: `Rasmga kobalt moshinasini joylab yasab ber`).")


@dp.message()
async def on_text(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if not is_allowed(uid) or not m.text:
        return
    txt = m.text.strip()
    if not txt:
        return

    async with lock:
        st = get_state()
        if st.get("chat_id") != m.chat.id:
            st["chat_id"] = m.chat.id
            save_json(STATE_FILE, st)

    try:
        await bot.send_chat_action(chat_id=m.chat.id, action="typing")
    except Exception:
        pass

    hist_str = "\n".join(histories[uid])
    intent = await detect_intent_with_ai(txt, hist_str, uid in last_photos)
    act = (intent.action or "chat").strip()

    if act == "add_task":
        res = add_task(intent.task_text or txt)
        await reply_safe(m, res)
        return

    if act == "list_tasks":
        await reply_safe(m, list_tasks())
        return

    if act == "done_task":
        num = int(intent.task_number or 0)
        if num > 0:
            await reply_safe(m, remove_or_complete_task(num))
        else:
            await reply_safe(m, "Qaysi raqamli vazifa bajarilganini ayting (masalan: `1-vazifa bajarildi`).")
        return

    if act == "clear_tasks":
        await reply_safe(m, clear_tasks())
        return

    if act == "add_reminder":
        now = now_local()
        if intent.delay_minutes and intent.delay_minutes > 0:
            run_dt = now + timedelta(minutes=int(intent.delay_minutes))
        elif intent.run_at:
            try:
                parsed_dt = datetime.strptime(intent.run_at.strip(), "%Y-%m-%d %H:%M")
                run_dt = parsed_dt.replace(tzinfo=TZ)
            except Exception:
                run_dt = now + timedelta(minutes=10)
        else:
            run_dt = now + timedelta(minutes=10)
        res = add_reminder_at(intent.reminder_text or txt, run_dt)
        await reply_safe(m, res)
        return

    if act == "list_reminders":
        await reply_safe(m, list_reminders())
        return

    if act == "generate_image":
        prompt = (intent.image_prompt or txt).strip()
        await bot.send_chat_action(chat_id=m.chat.id, action="upload_photo")
        img_bytes, warn = await asyncio.to_thread(generate_or_edit_image_sync, prompt, None)
        store_user_photo(uid, img_bytes)
        await m.answer_photo(BufferedInputFile(img_bytes, filename="generated.png"), caption=(warn or txt)[:200])
        return

    if act == "edit_last_image" and uid in last_photos:
        prompt = (intent.image_prompt or txt).strip()
        await bot.send_chat_action(chat_id=m.chat.id, action="upload_photo")
        edited, warn = await asyncio.to_thread(generate_or_edit_image_sync, prompt, last_photos[uid])
        store_user_photo(uid, edited)
        await m.answer_photo(BufferedInputFile(edited, filename="edited.png"), caption=(warn or txt)[:200])
        return

    ans = (intent.reply or "").strip()
    if not ans:
        histories[uid].append(f"Foydalanuvchi: {txt}")
        ans = await ask_gemini("\n".join(histories[uid]))
        histories[uid].append(f"Yordamchi: {ans}")
    else:
        histories[uid].append(f"Foydalanuvchi: {txt}")
        histories[uid].append(f"Yordamchi: {ans}")

    await reply_safe(m, ans)


async def scheduler_loop():
    await asyncio.sleep(5)
    while True:
        try:
            now = now_local()
            now_s = now.strftime("%Y-%m-%d %H:%M")
            day_s = now.strftime("%Y-%m-%d")
            hm_s = now.strftime("%H:%M")
            ts = now.timestamp()

            owner_msgs: list[str] = []
            due_people: list[dict] = []

            async with lock:
                st = get_state()
                changed = False
                for r in st["reminders"]:
                    if not r.get("sent") and r.get("run_at", "") <= now_s:
                        r["sent"] = True
                        changed = True
                        owner_msgs.append(f"Eslatma: {r.get('text', '')}")

                if hm_s == st.get("digest") and st.get("last_digest") != day_s:
                    st["last_digest"] = day_s
                    changed = True
                    tasks = load_json(TASKS_FILE, [])
                    owner_msgs.append(
                        "Bugungi vazifalar:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(tasks))
                        if tasks
                        else "Bugungi vazifalar ro'yxati bo'sh."
                    )

                nh = int(st.get("nudge_hours") or 0)
                if nh > 0 and (ts - float(st.get("last_nudge") or 0.0)) >= nh * 3600:
                    tasks = load_json(TASKS_FILE, [])
                    if tasks:
                        st["last_nudge"] = ts
                        changed = True
                        owner_msgs.append(
                            "Bajarilmagan vazifalar:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(tasks))
                        )

                if changed:
                    save_json(STATE_FILE, st)

                owner_cid = st.get("chat_id")
                people = load_json(PEOPLE_FILE, [])
                if isinstance(people, list):
                    for p in people:
                        hrs = max(1, int(p.get("hours") or 24))
                        if (ts - float(p.get("last_sent") or 0.0)) >= hrs * 3600:
                            due_people.append(p)

            if owner_cid:
                for msg in owner_msgs:
                    try:
                        await send_safe_text(int(owner_cid), msg)
                    except Exception:
                        pass

            for p in due_people:
                try:
                    p_msg = await ask_gemini(
                        f"{p['name']} ismli insonga qisqa, tabiiy va samimiy xabar yoz. Mavzu: {p['topic']}. Faqat xabar matnini yoz."
                    )
                    await send_safe_text(int(p["chat_id"]), p_msg)
                    async with lock:
                        ps = load_json(PEOPLE_FILE, [])
                        for item in ps:
                            if item.get("id") == p.get("id"):
                                item["last_sent"] = ts
                        save_json(PEOPLE_FILE, ps)
                except Exception:
                    pass
        except Exception:
            pass
        await asyncio.sleep(20)


async def keep_alive_loop():
    if not RENDER_EXTERNAL_URL:
        return
    await asyncio.sleep(60)
    url = RENDER_EXTERNAL_URL.rstrip("/") + "/"
    async with ClientSession() as session:
        while True:
            try:
                async with session.get(url, timeout=15):
                    pass
            except Exception:
                pass
            await asyncio.sleep(600)


async def main():
    app = web.Application()
    app.router.add_get("/", lambda req: web.Response(text="OK"))
    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.getenv("PORT", 8080))
    await web.TCPSite(runner, "0.0.0.0", port).start()

    asyncio.create_task(scheduler_loop())
    asyncio.create_task(keep_alive_loop())

    while True:
        try:
            await bot.delete_webhook(drop_pending_updates=True)
            await dp.start_polling(bot)
        except asyncio.CancelledError:
            raise
        except Exception:
            await asyncio.sleep(3)


if __name__ == "__main__":
    asyncio.run(main())
                        
