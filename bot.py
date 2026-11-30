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

if not BOT_TOKEN:
    raise RuntimeError("TELEGRAM_TOKEN topilmadi! Render Environment bo'limiga kiriting.")
if not GEMINI_KEY:
    raise RuntimeError("GEMINI_API_KEY topilmadi! Render Environment bo'limiga kiriting.")

client = genai.Client(api_key=GEMINI_KEY)
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

chat_memory: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=12))
user_photos: dict[int, bytes] = {}

TEXT_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash")
IMAGE_MODELS = ("gemini-2.5-flash-image", "imagen-4.0-generate-001", "imagen-3.0-generate-002")


async def ask_ai(prompt: str, photo: bytes | None = None) -> str:
    contents = [genai_types.Part.from_bytes(data=photo, mime_type="image/jpeg"), prompt] if photo else prompt
    last_err = ""
    for model in TEXT_MODELS:
        try:
            resp = await asyncio.to_thread(
                client.models.generate_content,
                model=model,
                contents=contents,
                config=genai_types.GenerateContentConfig(
                    system_instruction="Sen aqlli va foydali AI yordamchisisan. O'zbek tilida aniq va tabiiy javob ber.",
                ),
            )
            txt = (getattr(resp, "text", None) or "").strip()
            if txt:
                return txt
        except Exception as e:
            last_err = f"{model}: {e}"
            continue
    return f"Xato: {last_err[:220]}" if last_err else "Hozir javob berib bo'lmadi."


async def make_ai_photo(prompt: str, src_photo: bytes | None = None) -> tuple[bytes | None, str | None]:
    clean_prompt = prompt.strip()
    for prefix in (
        "rasm chiz:",
        "rasm chiz",
        "rasm yasab ber:",
        "rasm yasab ber",
        "rasm yasa:",
        "rasm yasa",
        "/img",
    ):
        if clean_prompt.lower().startswith(prefix):
            clean_prompt = clean_prompt[len(prefix) :].strip(" :.-")
            break
    if not clean_prompt:
        clean_prompt = prompt.strip()

    contents = (
        [genai_types.Part.from_bytes(data=src_photo, mime_type="image/jpeg"), clean_prompt]
        if src_photo
        else clean_prompt
    )
    errors: list[str] = []

    for model in IMAGE_MODELS:
        try:
            if model.startswith("imagen-"):
                if src_photo:
                    continue
                resp = await asyncio.to_thread(
                    client.models.generate_images,
                    model=model,
                    prompt=clean_prompt,
                    config=genai_types.GenerateImagesConfig(number_of_images=1),
                )
                imgs = getattr(resp, "generated_images", None) or []
                if imgs and getattr(getattr(imgs[0], "image", None), "image_bytes", None):
                    return bytes(imgs[0].image.image_bytes), None
                errors.append(f"{model}: bo'sh javob")
                continue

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
                        return bytes(inline.data), None
            errors.append(f"{model}: rasm qaytmadi")
        except Exception as e:
            errors.append(f"{model}: {e}")
            continue

    return None, " | ".join(errors)[:300] if errors else "Rasm yaratib bo'lmadi."


@dp.message(CommandStart())
async def start(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    chat_memory[uid].clear()
    await m.answer(
        "Tayyor! Savol yozing, rasm chizdirish uchun 'Rasm chiz: ...' deb yozing "
        "yoki rasm yuborib tagiga nima qilish kerakligini yozing."
    )


@dp.message(F.photo)
async def photo_handler(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    buf = io.BytesIO()
    await bot.download(m.photo[-1], destination=buf)
    raw = buf.getvalue()
    user_photos[uid] = raw

    cap = (m.caption or "").strip()
    if not cap:
        await m.answer("Rasm saqlandi. Endi tagiga izoh yozib yuboring.")
        return

    await bot.send_chat_action(m.chat.id, "upload_photo")
    out_img, err = await make_ai_photo(cap, raw)
    if out_img:
        user_photos[uid] = out_img
        await m.answer_photo(BufferedInputFile(out_img, filename="result.png"))
    else:
        ans = await ask_ai(cap, raw)
        await m.answer(ans if not ans.startswith("Xato:") else (err or ans))


@dp.message(F.text)
async def text_handler(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    txt = (m.text or "").strip()
    if not txt:
        return

    low = txt.lower()
    is_img_req = any(k in low for k in ("rasm chiz", "rasm yas", "rasm yasa", "/img", "draw ", "generate image"))
    if is_img_req:
        await bot.send_chat_action(m.chat.id, "upload_photo")
        out_img, err = await make_ai_photo(txt, None)
        if out_img:
            user_photos[uid] = out_img
            await m.answer_photo(BufferedInputFile(out_img, filename="result.png"))
        else:
            await m.answer(f"Rasm chizilmadi: {err or 'noma’lum xato'}")
        return

    await bot.send_chat_action(m.chat.id, "typing")
    chat_memory[uid].append(f"User: {txt}")
    ans = await ask_ai("\n".join(chat_memory[uid]))
    chat_memory[uid].append(f"AI: {ans}")
    await m.answer(ans[:4000])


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
    
