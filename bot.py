import ast
import asyncio
import io
import json
import operator
import os
import re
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
TZ_NAME = os.getenv("TZ_NAME", "Asia/Tashkent").strip() or "Asia/Tashkent"

if not TELEGRAM_TOKEN or not GEMINI_API_KEY:
    raise RuntimeError("TELEGRAM_TOKEN va GEMINI_API_KEY environment variable'lari o'rnatilishi shart!")

try:
    TZ = ZoneInfo(TZ_NAME)
except Exception:
    TZ = ZoneInfo("Asia/Tashkent")

TEXT_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]

TASKS_FILE = "tasks.json"
STATE_FILE = "reminders.json"
PEOPLE_FILE = "contacts.json"
MAX_TG_LEN = 4000

SYSTEM_PROMPT = """
Sen foydalanuvchining kuchli, aqlli va ishonchli shaxsiy AI yordamchisisisan.
Qoidalar:
- Qisqa, lo'nda, aniq, foydali va do'stona uslubda javob ber.
- Keraksiz kirish gaplarsiz darhol aniq javob yoki tayyor natija ber.
- Asosiy til: O'zbek tili (foydalanuvchi boshqa tilda so'rasa, o'sha tilda javob ber).
"""

client = genai.Client(api_key=GEMINI_API_KEY)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

histories: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=16))
last_photos: dict[int, bytes] = {}
cached_model: str | None = None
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
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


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


# ==================== XAVFSIZ MATEMATIK KALKULYATOR ====================

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast(node):
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
            raise ValueError("Daraja juda katta")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Nolga bo'lish mumkin emas")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError("Ruxsat etilmagan ifoda")


def try_calculate(text: str) -> str | None:
    expr = text.strip().lower()
    expr = expr.replace("×", "*").replace("x", "*").replace("÷", "/").replace(":", "/")
    expr = expr.replace(",", ".")
    expr = re.sub(r"\^", "**", expr)
    expr = re.sub(r"^(hisobla|hisoblab\s*ber|necha\s*bo'ladi|qancha)\s*:?\s*", "", expr).rstrip("=? ")

    if not expr or not re.search(r"[+\-*/%]", expr):
        return None
    if not re.fullmatch(r"[0-9+\-*/().%\s]+", expr):
        return None
    if not re.search(r"\d", expr):
        return None

    try:
        tree = ast.parse(expr, mode="eval")
        val = _eval_ast(tree)
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        elif isinstance(val, float):
            val = round(val, 8)
        return f"Natija: {val}"
    except ZeroDivisionError:
        return "Xatolik: nolga bo'lish mumkin emas."
    except Exception:
        return None


# ==================== VAZIFALAR & ESLATMALAR ====================

def add_task(task_text: str) -> str:
    cleaned = re.sub(r"\s+", " ", task_text).strip(" .,-\"'`")
    if not cleaned:
        return "Vazifa matnini yozing. Masalan: `Ertaga 09:00 da darsga borishni vazifalarga qo'sh`"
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
    return f"{num}-raqamli vazifa topilmadi. Jami {len(tasks)} ta vazifa bor."


def clear_tasks() -> str:
    save_json(TASKS_FILE, [])
    return "Barcha vazifalar tozalandi."


def add_reminder(text: str, run_dt: datetime) -> str:
    st = get_state()
    reminders = st["reminders"]
    rid = max([int(r.get("id", 0)) for r in reminders], default=0) + 1
    stamp = run_dt.strftime("%Y-%m-%d %H:%M")
    reminders.append({"id": rid, "text": text.strip(), "run_at": stamp, "sent": False})
    save_json(STATE_FILE, st)
    return f"Eslatma #{rid} saqlandi ({stamp}): {text.strip()}"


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


def parse_reminder(text: str) -> str | None:
    low = text.lower().strip()
    if "eslat" not in low:
        return None

    now = now_local()
    m_rel = re.search(r"(\d+)\s*(daqiqa|minut|soat)(?:dan)?\s*(?:keyin|so'ng|song)?", low)
    if m_rel:
        val = int(m_rel.group(1))
        unit = m_rel.group(2)
        dt = now + (timedelta(minutes=val) if unit.startswith(("daqiqa", "minut")) else timedelta(hours=val))
        clean = re.sub(r"(?i)\b\d+\s*(?:daqiqa|minut|soat)(?:dan)?\s*(?:keyin|so'ng|song)?\b", " ", text)
        clean = re.sub(r"(?i)\b(?:menga|meni|unga|soat|da|ni|deb|haqida|eslat(?:ib\s*qo'y|ib\s*qoy)?|eslatma)\b", " ", clean)
        clean = re.sub(r"\s+", " ", clean).strip(" .,-\"'") or "Eslatma"
        return add_reminder(clean, dt)

    m_tm = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", low)
    if m_tm:
        hh, mm = int(m_tm.group(1)), int(m_tm.group(2))
        day = (now + timedelta(days=1)).date() if "ertaga" in low else now.date()
        dt = datetime(day.year, day.month, day.day, hh, mm, tzinfo=TZ)
        if "ertaga" not in low and dt <= now:
            dt += timedelta(days=1)
        clean = re.sub(r"(?i)\b(?:ertaga|bugun|soat|da|menga|meni|ni|deb|haqida|eslat(?:ib\s*qo'y|ib\s*qoy)?|eslatma)\b", " ", text)
        clean = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", " ", clean)
        clean = re.sub(r"\s+", " ", clean).strip(" .,-\"'") or "Eslatma"
        return add_reminder(clean, dt)

    return None


def handle_task_and_reminder(text: str) -> str | None:
    low = text.lower().strip()
    if low.startswith("/"):
        return None

    rem = parse_reminder(text)
    if rem:
        return rem

    if any(k in low for k in ["vazifalarni tozala", "barcha vazifani o'chir", "barcha vazifani ochir", "hammasini o'chir", "hammasini ochir"]):
        return clear_tasks()

    if any(k in low for k in ["qo'sh", "qosh"]):
        clean = re.sub(
            r"(?i)\b(?:vazifalar(?:imga|ga)?|vazifa|qo'sh(?:ib\s*qo'y|ib\s*qoy)?|qosh(?:ib\s*qo'y|ib\s*qoy)?|ni)\b",
            " ",
            text,
        )
        clean = re.sub(r"\s+", " ", clean).strip(" .,-\"'")
        return add_task(clean)

    if any(k in low for k in ["bajardim", "bajarildi", "o'chir", "ochir", "olib tashla", "yakunladim"]):
        m = re.search(r"(\d+)", low)
        if m:
            return remove_or_complete_task(int(m.group(1)))

    if low in {"vazifalar", "vazifalarim", "vazifa", "ro'yxat", "royxat"} or any(
        k in low for k in ["qanday vazifa", "vazifalarni ko'rsat", "vazifalarni korsat"]
    ):
        return list_tasks()

    return None


# ==================== GEMINI AI ====================

def _discover_models() -> list[str]:
    found = list(TEXT_MODELS)
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "").strip()
            if not name or "gemini" not in name.lower():
                continue
            if any(skip in name.lower() for skip in ["embedding", "imagen", "veo", "aqa", "tts"]):
                continue
            if name not in found:
                found.append(name)
    except Exception:
        pass
    return found


def _call_model_sync(model_name: str, prompt: str, sys_prompt: str) -> str:
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            system_instruction=sys_prompt,
            temperature=0.55,
        ),
    )
    txt = getattr(resp, "text", None)
    return txt.strip() if txt else ""


async def ask_gemini(prompt: str, sys_prompt: str = SYSTEM_PROMPT) -> str:
    global cached_model
    candidates = await asyncio.to_thread(_discover_models)
    if cached_model:
        if cached_model in candidates:
            candidates.remove(cached_model)
        candidates.insert(0, cached_model)

    last_err = ""
    for m_name in candidates:
        for attempt in range(2):
            try:
                out = await asyncio.to_thread(_call_model_sync, m_name, prompt, sys_prompt)
                if out:
                    cached_model = m_name
                    return out
            except Exception as e:
                last_err = str(e)
                s = last_err.lower()
                if "503" in s or "unavailable" in s or "429" in s or "resource_exhausted" in s:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                break

    detail = f" ({last_err[:120]})" if last_err else ""
    return (
        f"AI modeli hozir vaqtincha javob bera olmadi{detail}.\n"
        "Lekin kalkulyator, vazifalar (`Vazifalar`), eslatmalar va rasm tahrirlash ishlaydi."
    )


# ==================== RASM YARATISH VA TAHRIRLASH ====================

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


def _make_card(title_text: str) -> Image.Image:
    w, h = 900, 900
    img = Image.new("RGB", (w, h), (20, 28, 48))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([60, 140, 840, 760], radius=32, fill=(30, 42, 70), outline=(90, 160, 255), width=3)
    font_h = _get_font(40)
    font_b = _get_font(30)
    draw.text((100, 190), "AI STUDIO", fill=(130, 195, 255), font=font_h)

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
        draw.text((100, y), ln, fill=(245, 248, 255), font=font_b)
        y += 48
    return img


def process_image_sync(prompt: str, src_bytes: bytes | None = None) -> bytes:
    if not src_bytes:
        try:
            res = client.models.generate_images(
                model="imagen-3.0-generate-002",
                prompt=prompt,
                config=genai_types.GenerateImagesConfig(number_of_images=1, output_mime_type="image/png"),
            )
            gen = getattr(res, "generated_images", None) or []
            if gen:
                b = getattr(getattr(gen[0], "image", None), "image_bytes", None)
                if b:
                    return bytes(b)
        except Exception:
            pass
        img = _make_card(prompt)
    else:
        img = Image.open(io.BytesIO(src_bytes)).convert("RGB")
        low = prompt.lower()
        if any(k in low for k in ["oq-qora", "kulrang", "gray", "b&w"]):
            img = img.convert("L").convert("RGB")
        if any(k in low for k in ["xira", "blur"]):
            img = img.filter(ImageFilter.GaussianBlur(radius=4))
        if any(k in low for k in ["keskin", "sharp"]):
            img = img.filter(ImageFilter.SHARPEN)
        if any(k in low for k in ["yorqin", "bright"]):
            img = ImageEnhance.Brightness(img).enhance(1.35)
        if any(k in low for k in ["kontrast", "contrast"]):
            img = ImageEnhance.Contrast(img).enhance(1.35)
        if any(k in low for k in ["aylantir", "rotate"]):
            m = re.search(r"(\d+)", low)
            deg = int(m.group(1)) if m else 90
            img = img.rotate(-deg, expand=True)

        m_q = re.search(r"['\"](.+?)['\"]", prompt)
        label = m_q.group(1) if m_q else (prompt if any(k in low for k in ["yoz", "matn", "text"]) else "")
        if label:
            draw = ImageDraw.Draw(img)
            fnt = _get_font(max(22, min(img.width, img.height) // 20))
            draw.text((25, max(20, img.height - 70)), label[:55], fill=(255, 255, 255), font=fnt)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ==================== BUYRUQLAR ====================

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
        "Bot tayyor va yangilandi!\n\n"
        "• Vazifa: `Ertaga 09:00 da darsga borishni vazifalarga qo'sh`, `Vazifalar`, `1-vazifani bajardim`\n"
        "• Eslatma: `10 daqiqadan keyin suv ichishni eslat` yoki `Ertaga 09:00 da darsni eslat`\n"
        "• Hisobot: `/digest 08:30` | `/remind_every 6` | `/reminders`\n"
        "• Odamga avto-xabar: `/add_person Ism chat_id soat Mavzu`, `/people`, `/del_person id`, `/send_now id`\n"
        "• Rasm: `/img matn` yoki rasm yuborib `/img oq-qora` / `/img 'Matn'`\n"
        "• Kalkulyator: `25 * 48`, `(100 - 15) / 5`",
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
        await m.answer("Format: `/add_person Baxtiyor 123456789 24 Dars va o'qish bo'yicha motivatsiya`")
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
            "topic": mt.group(4).strip() or "Do'stona hol-ahvol so'rash va foydali maslahat",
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
        await m.answer(f"Yuborilmadi (foydalanuvchi botga /start bosmagan bo'lishi mumkin): {str(e)[:150]}")


@dp.message(Command("img"))
async def cmd_img(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if not is_allowed(uid):
        return
    prompt = (m.text or "").replace("/img", "", 1).strip() or "AI rasm"
    await bot.send_chat_action(chat_id=m.chat.id, action="upload_photo")
    img_bytes = await asyncio.to_thread(process_image_sync, prompt, last_photos.get(uid))
    last_photos[uid] = img_bytes
    await m.answer_photo(BufferedInputFile(img_bytes, filename="result.png"), caption=prompt[:100])


@dp.message(F.photo)
async def on_photo(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if not is_allowed(uid):
        return
    buf = io.BytesIO()
    await bot.download(m.photo[-1], destination=buf)
    raw = buf.getvalue()
    last_photos[uid] = raw
    cap = (m.caption or "").strip()
    if cap:
        await bot.send_chat_action(chat_id=m.chat.id, action="upload_photo")
        edited = await asyncio.to_thread(process_image_sync, cap, raw)
        last_photos[uid] = edited
        await m.answer_photo(BufferedInputFile(edited, filename="edited.png"), caption=cap[:100])
    else:
        await m.answer("Rasm saqlandi! Tahrirlash uchun `/img oq-qora`, `/img yorqin` yoki `/img 'Matn'` deb yozing.")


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
        loc_reply = handle_task_and_reminder(txt)

    if loc_reply:
        await reply_safe(m, loc_reply)
        return

    calc_reply = try_calculate(txt)
    if calc_reply:
        await reply_safe(m, calc_reply)
        return

    try:
        await bot.send_chat_action(chat_id=m.chat.id, action="typing")
    except Exception:
        pass

    histories[uid].append(f"Foydalanuvchi: {txt}")
    ans = await ask_gemini("\n".join(histories[uid]))
    histories[uid].append(f"Yordamchi: {ans}")
    await reply_safe(m, ans)


# ==================== FON REJASI ====================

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
