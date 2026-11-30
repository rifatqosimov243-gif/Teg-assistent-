import asyncio
import json
import os
import re
from collections import defaultdict, deque
from aiohttp import web
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command, CommandStart
from google import genai
from google.genai import types as genai_types

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID", "0"))

if not TELEGRAM_TOKEN or not GEMINI_API_KEY:
    raise RuntimeError("TELEGRAM_TOKEN va GEMINI_API_KEY environment variable'lari o'rnatilishi shart!")

PREFERRED_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.8-flash-lite",
    "gemini-3.7-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]

TASKS_FILE = "tasks.json"
MAX_TG_MSG_LEN = 4000

SYSTEM_PROMPT = """
Sen foydalanuvchining shaxsiy AI yordamchisi va kunlik ko'makchisisan.
Qoidalar:
- Qisqa, lo'nda, aniq, foydali va do'stona uslubda javob ber.
- Keraksiz cho'zib yuborishdan qoch, darhol amaliy yechim yoki natija ber.
- Kod, tarjima, g'oya, matn yozish, reja tuzish yoki tushuntirishda aniq bo'l.
- Asosiy til: O'zbek tili (agar foydalanuvchi boshqa tilda so'rasa, o'sha tilda javob ber).
"""

client = genai.Client(api_key=GEMINI_API_KEY)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

# Har bir foydalanuvchi uchun alohida kontekst va keshlangan ishchi model
user_histories: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=16))
cached_working_model: str | None = None
model_cache_lock = asyncio.Lock()


def is_authorized(user_id: int | None) -> bool:
    if ALLOWED_USER_ID == 0:
        return True
    return user_id == ALLOWED_USER_ID


async def send_long_message(message: types.Message, text: str):
    content = (text or "Bajarildi.").strip()
    if len(content) <= MAX_TG_MSG_LEN:
        await message.answer(content)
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
            await message.answer(chunk)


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


def add_task_item(task_text: str) -> str:
    cleaned = re.sub(r"\s+", " ", task_text).strip(" .,-\"'`")
    if not cleaned:
        return (
            "Vazifa matnini yozing.\n"
            "Masalan: `Ertaga soat 9:00 da darsga borishni vazifalarga qo'sh`"
        )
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


def handle_task_commands(text: str) -> str | None:
    lower = text.lower().strip()

    # Vazifalarni tozalash
    if any(k in lower for k in ["barcha vazifani o'chir", "barcha vazifani ochir", "vazifalarni tozala", "vazifalarni o'chir", "vazifalarni ochir"]):
        if "barcha" in lower or "tozala" in lower or "hammasini" in lower:
            return clear_tasks_item()

    # 1. Vazifa qo'shish
    if any(k in lower for k in ["qo'sh", "qosh", "eslat"]):
        task_part = text
        patterns = [
            r"(?i)\bvazifalar(?:imga|ga)?\s*(?:qo'sh|qosh)(?:ib\s*qo'y|ib\s*qoy)?\b",
            r"(?i)\bvazifalarga\b",
            r"(?i)\bvazifalarimga\b",
            r"(?i)\bvazifa\b",
            r"(?i)\b(?:qo'sh|qosh)(?:ib\s*qo'y|ib\s*qoy)?\b",
            r"(?i)\beslat(?:ib\s*qo'y|ib\s*qoy)?\b",
        ]
        for p in patterns:
            task_part = re.sub(p, " ", task_part)
        task_part = re.sub(r"\s+", " ", task_part).strip(" .,-\"'")
        return add_task_item(task_part)

    # 2. Vazifani bajarilgan deb belgilash / o'chirish
    if any(k in lower for k in ["bajardim", "bajarildi", "o'chir", "ochir", "olib tashla", "yakunladim"]):
        m = re.search(r"(\d+)", lower)
        if m:
            return complete_task_item(int(m.group(1)))

    # 3. Vazifalar ro'yxatini ko'rish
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


def _discover_models_sync() -> list[str]:
    models: list[str] = list(PREFERRED_MODELS)
    try:
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            short_name = raw_name.replace("models/", "").strip()
            if not short_name or "gemini" not in short_name.lower():
                continue
            # Faqat matn/chat modellarni ustuvor qo'yamiz, embedding/veo/imagen kabilarni oxiriga suramiz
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


def _call_gemini_sync(model_name: str, prompt: str) -> str:
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.5,
        ),
    )
    text = getattr(resp, "text", None)
    return text.strip() if text else ""


async def ask_gemini(prompt: str) -> str:
    global cached_working_model
    candidates = await _get_candidate_models()
    last_error = ""

    for model_name in candidates:
        for attempt in range(2):
            try:
                result = await asyncio.to_thread(_call_gemini_sync, model_name, prompt)
                if result:
                    async with model_cache_lock:
                        cached_working_model = model_name
                    return result
            except Exception as e:
                last_error = str(e)
                err_low = last_error.lower()
                print(f"[MODEL ERROR] {model_name} (attempt {attempt + 1}): {last_error[:200]}")

                if "503" in err_low or "unavailable" in err_low or "429" in err_low or "resource_exhausted" in err_low:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                if "404" in err_low or "not_found" in err_low or "invalid_argument" in err_low:
                    break
                break

    short_err = last_error[:160] if last_error else "vaqtinchalik javob yo'q"
    return (
        "Hozir AI modellari vaqtincha band bo'lib turibdi, lekin bot ishlayapti.\n"
        f"Sabab: {short_err}\n\n"
        "Vazifalar esa darhol ishlaydi:\n"
        "• `Ertaga soat 9:00 da darsga borishni vazifalarga qo'sh`\n"
        "• `Vazifalar`\n"
        "• `1-vazifani bajardim`"
    )


@dp.message(CommandStart())
async def start_handler(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        await message.answer("Kechirasiz, bu shaxsiy yordamchi bot.")
        return

    user_histories[uid].clear()
    await send_long_message(
        message,
        "Tayyorman! Vazifa qo'shish, ro'yxatni ko'rish, tarjima, kod, xabar matni yoki kunlik reja — yozing.\n\n"
        "Buyruqlar: /tasks, /clear, /help",
    )


@dp.message(Command("help"))
async def help_handler(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return
    await send_long_message(
        message,
        "Foydalanish bo'yicha qisqa qo'llanma:\n"
        "1. Vazifa qo'shish: `Ertaga soat 9:00 da darsga borishni vazifalarga qo'sh`\n"
        "2. Ro'yxatni ko'rish: `Vazifalar` yoki `/tasks`\n"
        "3. Vazifani yakunlash: `1-vazifani bajardim`\n"
        "4. Suhbat xotirasini tozalash: `/clear`\n"
        "5. Boshqa barcha savollar, kod, tarjima va matnlar — to'g'ridan-to'g'ri yozavering.",
    )


@dp.message(Command("tasks"))
async def tasks_command_handler(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return
    await send_long_message(message, list_tasks_item())


@dp.message(Command("clear"))
async def clear_command_handler(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return
    user_histories[uid].clear()
    await message.answer("Suhbat xotirasi tozalandi.")


@dp.message()
async def handle_message(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_authorized(uid):
        return

    if not message.text:
        await message.answer("Hozircha faqat matnli xabarlarga javob beraman.")
        return

    user_text = message.text.strip()
    if not user_text:
        return

    try:
        await bot.send_chat_action(chat_id=message.chat.id, action="typing")
    except Exception:
        pass

    # 1. Vazifa buyruqlarini darhol va xatosiz bajaramiz
    task_reply = handle_task_commands(user_text)
    if task_reply:
        user_histories[uid].append(f"Foydalanuvchi: {user_text}")
        user_histories[uid].append(f"Yordamchi: {task_reply}")
        await send_long_message(message, task_reply)
        return

    # 2. Oddiy savol/yordamlarni AI orqali qayta ishlaymiz
    user_histories[uid].append(f"Foydalanuvchi: {user_text}")
    context_prompt = "\n".join(user_histories[uid])
    ai_reply = await ask_gemini(context_prompt)

    user_histories[uid].append(f"Yordamchi: {ai_reply}")
    await send_long_message(message, ai_reply)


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
    await polling_loop()


if __name__ == "__main__":
    asyncio.run(main())
                
