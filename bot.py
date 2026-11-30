import asyncio
import json
import os
import re
from collections import deque
from aiohttp import web
from aiogram import Bot, Dispatcher, types
from aiogram.filters import CommandStart
from google import genai
from google.genai import types as genai_types

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID", "0"))

MODELS = [
    "gemini-3.8-flash",
    "gemini-3.8-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]

TASKS_FILE = "tasks.json"

SYSTEM_PROMPT = """
Sen foydalanuvchining shaxsiy AI yordamchisi va kunlik ko'makchisisan.
Qisqa, lo'nda, aniq va do'stona uslubda O'zbek tilida javob ber.
"""

client = genai.Client(api_key=GEMINI_API_KEY)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

chat_history = deque(maxlen=16)


def _load_tasks() -> list[str]:
    if not os.path.exists(TASKS_FILE):
        return []
    try:
        with open(TASKS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_tasks(tasks: list[str]):
    with open(TASKS_FILE, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)


def add_task_item(task_text: str) -> str:
    cleaned = task_text.strip().strip('"').strip("'")
    if not cleaned:
        return "Vazifa matnini yozing. Masalan: `Ertaga soat 9:00 da darsga borishni vazifalarga qo'sh`"
    tasks = _load_tasks()
    tasks.append(cleaned)
    _save_tasks(tasks)
    return f"Qo'shildi ({len(tasks)}-vazifa): {cleaned}"


def list_tasks_item() -> str:
    tasks = _load_tasks()
    if not tasks:
        return "Hozircha vazifalar ro'yxati bo'sh."
    lines = [f"{i + 1}. {t}" for i, t in enumerate(tasks)]
    return "Vazifalaringiz:\n" + "\n".join(lines)


def complete_task_item(num: int) -> str:
    tasks = _load_tasks()
    if 1 <= num <= len(tasks):
        removed = tasks.pop(num - 1)
        _save_tasks(tasks)
        return f"Bajarildi va o'chirildi: {removed}"
    return f"{num}-raqamli vazifa topilmadi."


def handle_task_commands(text: str) -> str | None:
    lower = text.lower().strip()

    # Vazifalar ro'yxatini ko'rish
    if any(k in lower for k in ["vazifalar", "qanday vazifa", "ro'yxat", "royxat", "vazifa ko'rsat", "vazifa korsat"]):
        if not any(w in lower for w in ["qo'sh", "qosh", "bajardim", "o'chir", "ochir"]):
            return list_tasks_item()

    # Vazifani bajarilgan deb belgilash / o'chirish (masalan: "1-vazifani bajardim" yoki "2 ni o'chir")
    if any(k in lower for k in ["bajardim", "bajarildi", "o'chir", "ochir", "olib tashla"]):
        m = re.search(r"(\d+)", lower)
        if m:
            return complete_task_item(int(m.group(1)))

    # Vazifa qo'shish
    if any(k in lower for k in ["qo'sh", "qosh", "eslat"]):
        task_part = text
        patterns = [
            r"(?i)vazifalar(?:imga|ga)?\s*(?:qo'sh|qosh)(?:ib\s*qo'y|ib\s*qoy)?\s*",
            r"(?i)vazifa\s*(?:qo'sh|qosh)(?:ib\s*qo'y|ib\s*qoy)?\s*",
            r"(?i)(?:qo'sh|qosh)(?:ib\s*qo'y|ib\s*qoy)?\s*",
            r"(?i)eslat(?:ib\s*qo'y|ib\s*qoy)?\s*",
        ]
        for p in patterns:
            task_part = re.sub(p, " ", task_part).strip()
        task_part = re.sub(r"(?i)\s+(?:ni|ni\s+vazifalarga|vazifalarga|vazifalarimga)\s*$", "", task_part).strip()
        return add_task_item(task_part)

    return None


async def ask_gemini(prompt: str) -> str | None:
    for model_name in MODELS:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.5,
                    ),
                )
                if resp and resp.text and resp.text.strip():
                    return resp.text.strip()
            except Exception as e:
                err = str(e)
                if "503" in err or "UNAVAILABLE" in err or "429" in err:
                    await asyncio.sleep(0.8 * (attempt + 1))
                    continue
                if "404" in err or "NOT_FOUND" in err:
                    break
                break
    return None


def is_authorized(user_id: int) -> bool:
    return ALLOWED_USER_ID == 0 or user_id == ALLOWED_USER_ID


@dp.message(CommandStart())
async def start_handler(message: types.Message):
    if not is_authorized(message.from_user.id):
        await message.answer("Kechirasiz, bu shaxsiy yordamchi bot.")
        return
    chat_history.clear()
    await message.answer(
        "Tayyorman! Vazifa qo'shish, ro'yxatni ko'rish, tarjima, kod yoki reja — yozing."
    )


@dp.message()
async def handle_message(message: types.Message):
    if not is_authorized(message.from_user.id):
        return

    if not message.text:
        await message.answer("Hozircha faqat matnli xabarlarga javob beraman.")
        return

    user_text = message.text.strip()
    await bot.send_chat_action(chat_id=message.chat.id, action="typing")

    # 1. Avval vazifa buyruqlarini darhol va xatosiz bajaramiz
    task_reply = handle_task_commands(user_text)
    if task_reply:
        chat_history.append(f"Foydalanuvchi: {user_text}")
        chat_history.append(f"Yordamchi: {task_reply}")
        await message.answer(task_reply)
        return

    # 2. Qolgan savollarga AI orqali javob beramiz
    chat_history.append(f"Foydalanuvchi: {user_text}")
    context_prompt = "\n".join(chat_history)
    ai_reply = await ask_gemini(context_prompt)

    if ai_reply:
        chat_history.append(f"Yordamchi: {ai_reply}")
        await message.answer(ai_reply)
    else:
        await message.answer(
            "Hozir AI modellari vaqtincha javob bermayapti, lekin vazifalar boshqaruvi ishlaydi.\n"
            "Masalan: `Ertaga soat 9:00 da darsga borishni vazifalarga qo'sh` yoki `Vazifalar`"
        )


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


async def main():
    await start_web_server()
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
    
