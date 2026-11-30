import asyncio
import io
import os
from collections import defaultdict, deque

from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import CommandStart
from aiogram.types import BufferedInputFile
from aiohttp import web
from google import genai
from google.genai import types as genai_types

BOT_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()
PORT = int(os.getenv("PORT", "10000"))

client = genai.Client(api_key=GEMINI_KEY)
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

chat_memory: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=12))
user_photos: dict[int, bytes] = {}


async def ask_ai(prompt: str, photo: bytes | None = None) -> str:
    contents = [genai_types.Part.from_bytes(data=photo, mime_type="image/jpeg"), prompt] if photo else prompt
    last_err = ""
    for model in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
        try:
            resp = await asyncio.to_thread(
                client.models.generate_content,
                model=model,
                contents=contents,
                config=genai_types.GenerateContentConfig(
                    system_instruction="Sen foydali AI yordamchisan. O'zbek tilida aniq va qisqa javob ber.",
                ),
            )
            if resp.text:
                return resp.text.strip()
        except Exception as e:
            last_err = str(e)
            continue
    return f"Xato: {last_err[:200]}" if last_err else "Hozir javob berib bo'lmadi."
    


async def make_ai_photo(prompt: str, src_photo: bytes | None = None) -> bytes | None:
    contents = [genai_types.Part.from_bytes(data=src_photo, mime_type="image/jpeg"), prompt] if src_photo else prompt
    for model in ("gemini-2.5-flash-image", "gemini-3.1-flash-lite-image"):
        try:
            resp = await asyncio.to_thread(
                client.models.generate_content,
                model=model,
                contents=contents,
                config=genai_types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            for cand in getattr(resp, "candidates", None) or []:
                for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        return bytes(inline.data)
        except Exception:
            continue
    return None


@dp.message(CommandStart())
async def start(m: types.Message):
    chat_memory[m.from_user.id].clear()
    await m.answer("Tayyor! Savol yozing yoki rasm yuborib tagiga nima qilish kerakligini yozing.")


@dp.message(F.photo)
async def photo_handler(m: types.Message):
    uid = m.from_user.id
    buf = io.BytesIO()
    await bot.download(m.photo[-1], destination=buf)
    raw = buf.getvalue()
    user_photos[uid] = raw

    cap = (m.caption or "").strip()
    if not cap:
        await m.answer("Rasm saqlandi. Tagiga izoh yozib yuboring.")
        return

    await bot.send_chat_action(m.chat.id, "upload_photo")
    out_img = await make_ai_photo(cap, raw)
    if out_img:
        user_photos[uid] = out_img
        await m.answer_photo(BufferedInputFile(out_img, filename="result.png"))
    else:
        ans = await ask_ai(cap, raw)
        await m.answer(ans)


@dp.message(F.text)
async def text_handler(m: types.Message):
    uid = m.from_user.id
    txt = m.text.strip()
    await bot.send_chat_action(m.chat.id, "typing")

    chat_memory[uid].append(f"User: {txt}")
    ans = await ask_ai("\n".join(chat_memory[uid]))
    chat_memory[uid].append(f"AI: {ans}")
    await m.answer(ans)


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", lambda req: web.Response(text="OK"))
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", PORT).start()


async def main():
    await start_web_server()
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
    
