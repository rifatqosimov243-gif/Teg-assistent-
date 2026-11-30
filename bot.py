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

MODELS = [
    "gemini-3.8-flash",
    "gemini-3.8-flash-lite",
    "gemini-3.7-flash",
    "gemini-2.5-flash",
]

TASKS_FILE = "tasks.json"

SYSTEM_PROMPT = """
Sen foydalanuvchining shaxsiy AI yordamchisi va kunlik ko'makchisisan.
Qoidalar:
- Qisqa, lo'nda, aniq va do'stona uslubda javob ber. Keraksiz uzun kirish so'zlaridan qoch.
- Agar foydalanuvchi biror ishni vazifalarga qo'shishni, eslatib qo'yishni, ro'yxatni ko'rishni yoki bajarilganini o'chirishni so'rasa, tegishli tool'dan foydalan.
- Kod, tarjima, g'oya yoki tahlil so'ralganda darhol tayyor va amaliy natija ber.
- Asosiy til: O'zbek tili.
"""

client = genai.Client(api_key=GEMINI_API_KEY)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

chat_history = deque(maxlen=16)

AGENT_TOOLS = genai_types.Tool(
    function_declarations=[
        genai_types.FunctionDeclaration(
            name="add_task",
            description="Foydalanuvchining vazifalar ro'yxatiga yangi vazifa qo'shadi.",
            parameters=genai_types.Schema(
                type=genai_types.Type.OBJECT,
                properties={
                    "task": genai_types.Schema(
                        type=genai_types.Type.STRING,
                        description="Qo'shiladigan vazifa matni (masalan: Ertaga soat 9:00 da darsga borish)",
                    )
                },
                required=["task"],
            ),
        ),
        genai_types.FunctionDeclaration(
            name="list_tasks",
            description="Foydalanuvchining barcha saqlangan vazifalari ro'yxatini qaytaradi.",
            parameters=genai_types.Schema(
                type=genai_types.Type.OBJECT,
                properties={},
            ),
        ),
        genai_types.FunctionDeclaration(
            name="complete_task",
            description="Berilgan tartib raqamidagi vazifani bajarilgan deb belgilab ro'yxatdan o'chiradi.",
            parameters=genai_types.Schema(
                type=genai_types.Type.OBJECT,
                properties={
                    "task_number": genai_types.Schema(
                        type=genai_types.Type.INTEGER,
                        description="O'chiriladigan vazifaning 1 dan boshlanuvchi tartib raqami",
                    )
                },
                required=["task_number"],
            ),
        ),
    ]
)


def _load_tasks() -> list[str]:
    if not os.path.exists(TASKS_FILE):
        return []
    with open(TASKS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_tasks(tasks: list[str]):
    with open(TASKS_FILE, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)


def run_tool(name: str, args: dict) -> str:
    if name == "add_task":
        task_text = str(args.get("task", "")).strip()
        if not task_text:
            return "Vazifa matni bo'sh bo'lmasligi kerak."
        tasks = _load_tasks()
        tasks.append(task_text)
        _save_tasks(tasks)
        return f"Vazifa qo'shildi: '{task_text}'. Jami: {len(tasks)} ta."

    if name == "list_tasks":
        tasks = _load_tasks()
        if not tasks:
            return "Hozircha vazifalar ro'yxati bo'sh."
        return "\n".join(f"{i + 1}. {t}" for i, t in enumerate(tasks))

    if name == "complete_task":
        num = int(args.get("task_number", 0))
        tasks = _load_tasks()
        if 1 <= num <= len(tasks):
            removed = tasks.pop(num - 1)
            _save_tasks(tasks)
            return f"Bajarildi va o'chirildi: '{removed}'."
        return "Bunday raqamli vazifa topilmadi."

    return "Noma'lum amal."


def _local_fallback_task_handler(text: str) -> str | None:
    lower = text.lower()
    if any(k in lower for k in ["vazifalarim", "qanday vazifa", "ro'yxat", "royxat", "vazifalarni ko'rsat", "vazifalarni korsat"]):
        return run_tool("list_tasks", {})
    if "qo'sh" in lower or "qosh" in lower:
        cleaned = (
            text.replace("vazifalarimga qo'sh", "")
            .replace("vazifalarimga qosh", "")
            .replace("vazifalarga qo'sh", "")
            .replace("vazifalarga qosh", "")
            .replace("qo'shib qo'y", "")
            .replace("qoshib qoy", "")
            .strip()
        )
        if cleaned:
            return run_tool("add_task", {"task": cleaned})
    return None


async def generate_with_retry(contents, config):
    last_error = None
    for model_name in MODELS:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                    await asyncio.sleep(1.2 * (attempt + 1))
                    continue
                if "404" in err_str or "NOT_FOUND" in err_str:
                    break
                raise
    raise last_error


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
    chat_history.append(f"Foydalanuvchi: {user_text}")
    context_prompt = "\n".join(chat_history)

    config = genai_types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[AGENT_TOOLS],
        temperature=0.5,
    )

    try:
        await bot.send_chat_action(chat_id=message.chat.id, action="typing")

        response = await generate_with_retry(context_prompt, config)

        calls = getattr(response, "function_calls", None) or []
        if calls:
            tool_results = []
            for fc in calls:
                res = run_tool(fc.name, dict(fc.args or {}))
                tool_results.append(f"[{fc.name} natijasi]: {res}")

            follow_up_prompt = (
                f"{context_prompt}\n"
                + "\n".join(tool_results)
                + "\nYuqoridagi natijaga asoslanib foydalanuvchiga qisqa va aniq javob ber."
            )
            try:
                final_response = await generate_with_retry(
                    follow_up_prompt,
                    genai_types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.5,
                    ),
                )
                reply_text = (final_response.text or "\n".join(tool_results)).strip()
            except Exception:
                reply_text = "\n".join(tool_results)
        else:
            reply_text = (response.text or "Bajarildi.").strip()

        chat_history.append(f"Yordamchi: {reply_text}")
        await message.answer(reply_text)

    except Exception as e:
        print(f"Xatolik: {e}")
        local_res = _local_fallback_task_handler(user_text)
        if local_res:
            await message.answer(f"{local_res}\n(Server vaqtincha band bo'lsa ham vazifa saqlandi.)")
            return
        await message.answer("Serverda vaqtinchalik yuklama bor. 10–15 soniyadan keyin yana yozib ko'ring.")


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
    
