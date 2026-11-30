import asyncio
import json
import os
from collections import deque
from aiohttp import web
from aiogram import Bot, Dispatcher, types
from aiogram.filters import CommandStart
from google import genai
from google.genai import types as genai_types

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID", "0"))

TASKS_FILE = "tasks.json"

SYSTEM_PROMPT = """
Sen foydalanuvchining shaxsiy AI yordamchisi va kunlik ko'makchisisan.
Qoidalar:
- Qisqa, lo'nda, aniq va do'stona uslubda javob ber. Keraksiz uzun kirish so'zlaridan qoch.
- Agar foydalanuvchi biror ishni eslatib qo'yishni, rejaga qo'shishni yoki vazifalar ro'yxatini ko'rishni/o'chirishni so'rasa, tegishli funksiyalardan (tools) foydalan.
- Kod, tarjima, g'oya yoki tahlil so'ralganda darhol tayyor va amaliy natija ber.
- Asosiy til: O'zbek tili (so'ralsa rus yoki ingliz tilida ham bemalol ishla).
"""

client = genai.Client(api_key=GEMINI_API_KEY)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

chat_history = deque(maxlen=20)


def _load_tasks() -> list[str]:
    if not os.path.exists(TASKS_FILE):
        return []
    with open(TASKS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_tasks(tasks: list[str]):
    with open(TASKS_FILE, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)


def add_task(task: str) -> str:
    """Foydalanuvchining vazifalar (to-do) ro'yxatiga yangi vazifa qo'shadi."""
    tasks = _load_tasks()
    tasks.append(task)
    _save_tasks(tasks)
    return f"Vazifa qo'shildi: '{task}'. Jami vazifalar soni: {len(tasks)}."


def list_tasks() -> str:
    """Foydalanuvchining barcha saqlangan vazifalari ro'yxatini qaytaradi."""
    tasks = _load_tasks()
    if not tasks:
        return "Hozircha saqlangan vazifalar yo'q."
    return "\n".join(f"{i+1}. {t}" for i, t in enumerate(tasks))


def complete_task(task_number: int) -> str:
    """Berilgan tartib raqamidagi vazifani bajarilgan deb belgilab ro'yxatdan o'chiradi."""
    tasks = _load_tasks()
    if 1 <= task_number <= len(tasks):
        removed = tasks.pop(task_number - 1)
        _save_tasks(tasks)
        return f"Bajarildi va o'chirildi: '{removed}'."
    return "Bunday raqamli vazifa topilmadi."


def is_authorized(user_id: int) -> bool:
    return ALLOWED_USER_ID == 0 or user_id == ALLOWED_USER_ID


@dp.message(CommandStart())
async def start_handler(message: types.Message):
    if not is_authorized(message.from_user.id):
        await message.answer("Kechirasiz, bu shaxsiy yordamchi bot.")
        return
    chat_history.clear()
    await message.answer(
        "Tayyorman! Vazifa qo'shish, matn tahlili, tarjima, kod yoki kunlik reja — xohlagan narsani yozing."
    )


@dp.message()
async def handle_message(message: types.Message):
    if not is_authorized(message.from_user.id):
        return

    if not message.text:
        await message.answer("Hozircha matnli xabarlar bilan ishlayman.")
        return

    chat_history.append(
        genai_types.Content(role="user", parts=[genai_types.Part.from_text(text=message.text)])
    )

    try:
        await bot.send_chat_action(chat_id=message.chat.id, action="typing")

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=list(chat_history),
            config=genai_types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=[add_task, list_tasks, complete_task],
                temperature=0.6,
            ),
        )

        reply_text = response.text or "Bajarildi."
        chat_history.append(
            genai_types.Content(role="model", parts=[genai_types.Part.from_text(text=reply_text)])
        )
        await message.answer(reply_text)

    except Exception as e:
        print(f"Xatolik: {e}")
        await message.answer("Texnik xatolik yuz berdi, qayta urinib ko'ring.")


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
  
