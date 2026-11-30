import asyncio, io, json, os, re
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
TZ = ZoneInfo(os.getenv("TZ_NAME", "Asia/Tashkent").strip() or "Asia/Tashkent")

MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
TASKS_FILE, STATE_FILE, PEOPLE_FILE = "tasks.json", "reminders.json", "contacts.json"
SYS_PROMPT = "Sen foydalanuvchining qisqa, aniq va foydali O'zbek tilidagi AI yordamchisisisan."

client = genai.Client(api_key=GEMINI_API_KEY)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

histories: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=12))
last_photos: dict[int, bytes] = {}
lock = asyncio.Lock()


def ok(uid: int | None) -> bool:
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
        "chat_id": ALLOWED_USER_ID or None,
        "digest": "08:30",
        "last_digest": "",
        "nudge_hours": 6,
        "last_nudge": 0.0,
        "reminders": [],
    }
    data = load_json(STATE_FILE, {})
    if isinstance(data, dict):
        base.update(data)
    return base


async def ask_ai(prompt: str, sys_txt: str = SYS_PROMPT) -> str:
    for m in MODELS:
        for _ in range(2):
            try:
                r = await asyncio.to_thread(
                    client.models.generate_content,
                    model=m,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(system_instruction=sys_txt, temperature=0.5),
                )
                if r and r.text and r.text.strip():
                    return r.text.strip()
            except Exception as e:
                s = str(e).lower()
                if "503" in s or "unavailable" in s or "429" in s:
                    await asyncio.sleep(1)
                    continue
                break
    return "AI hozir vaqtincha band, lekin vazifalar va eslatmalar ishlaydi."


def handle_local(text: str) -> str | None:
    low = text.lower().strip()
    now = datetime.now(TZ)

    if "eslat" in low:
        m_rel = re.search(r"(\d+)\s*(daqiqa|minut|soat)", low)
        m_tm = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", low)
        dt = None
        if m_rel:
            val = int(m_rel.group(1))
            dt = now + (timedelta(minutes=val) if m_rel.group(2).startswith(("d", "m")) else timedelta(hours=val))
        elif m_tm:
            d = (now + timedelta(days=1)).date() if "ertaga" in low else now.date()
            dt = datetime(d.year, d.month, d.day, int(m_tm.group(1)), int(m_tm.group(2)), tzinfo=TZ)
            if "ertaga" not in low and dt <= now:
                dt += timedelta(days=1)
        if dt:
            clean = re.sub(r"(?i)\b(ertaga|bugun|soat|da|menga|meni|eslat(?:ib\s*qo'y|ib\s*qoy)?|ni)\b|\b\d+\s*(daqiqa|minut|soat)(?:dan)?\s*(?:keyin)?\b|\b([01]?\d|2[0-3]):([0-5]\d)\b", " ", text)
            clean = re.sub(r"\s+", " ", clean).strip(" .,-\"'") or "Eslatma"
            st = get_state()
            rid = max([x.get("id", 0) for x in st["reminders"]], default=0) + 1
            st["reminders"].append({"id": rid, "text": clean, "run_at": dt.strftime("%Y-%m-%d %H:%M"), "sent": False})
            save_json(STATE_FILE, st)
            return f"Eslatma #{rid} ({dt.strftime('%Y-%m-%d %H:%M')}): {clean}"

    if any(w in low for w in ["qo'sh", "qosh"]) and not low.startswith("/"):
        clean = re.sub(r"(?i)\b(vazifalar(?:imga|ga)?|vazifa|qo'sh(?:ib\s*qo'y|ib\s*qoy)?|qosh(?:ib\s*qo'y|ib\s*qoy)?|ni)\b", " ", text)
        clean = re.sub(r"\s+", " ", clean).strip(" .,-\"'")
        if clean:
            tasks = load_json(TASKS_FILE, [])
            tasks.append(clean)
            save_json(TASKS_FILE, tasks)
            return f"Qo'shildi ({len(tasks)}): {clean}"

    if any(w in low for w in ["bajardim", "o'chir", "ochir"]):
        m = re.search(r"(\d+)", low)
        if m:
            idx = int(m.group(1)) - 1
            tasks = load_json(TASKS_FILE, [])
            if 0 <= idx < len(tasks):
                done = tasks.pop(idx)
                save_json(TASKS_FILE, tasks)
                return f"O'chirildi: {done}"

    if low in {"vazifalar", "vazifalarim", "ro'yxat", "royxat"} or "qanday vazifa" in low:
        tasks = load_json(TASKS_FILE, [])
        return "Vazifalar:\n" + "\n".join(f"{i+1}. {t}" for i, t in enumerate(tasks)) if tasks else "Vazifalar bo'sh."

    return None


def make_image(prompt: str, src_bytes: bytes | None = None) -> bytes:
    if not src_bytes:
        try:
            res = client.models.generate_images(
                model="imagen-3.0-generate-002",
                prompt=prompt,
                config=genai_types.GenerateImagesConfig(number_of_images=1, output_mime_type="image/png"),
            )
            imgs = getattr(res, "generated_images", None) or []
            if imgs and getattr(getattr(imgs[0], "image", None), "image_bytes", None):
                return bytes(imgs[0].image.image_bytes)
        except Exception:
            pass
        img = Image.new("RGB", (800, 800), (24, 34, 58))
    else:
        img = Image.open(io.BytesIO(src_bytes)).convert("RGB")
        low = prompt.lower()
        if "oq-qora" in low or "kulrang" in low:
            img = img.convert("L").convert("RGB")
        if "xira" in low:
            img = img.filter(ImageFilter.GaussianBlur(3))
        if "yorqin" in low:
            img = ImageEnhance.Brightness(img).enhance(1.3)
        if "kontrast" in low:
            img = ImageEnhance.Contrast(img).enhance(1.3)

    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((30, 30), prompt[:70], fill=(255, 255, 255), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@dp.message(CommandStart())
async def cmd_start(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if not ok(uid):
        return
    async with lock:
        st = get_state()
        st["chat_id"] = m.chat.id
        save_json(STATE_FILE, st)
    histories[uid].clear()
    await m.answer(
        "Tayyor! Buyruqlar:\n"
        "/tasks — vazifalar | /digest 08:30 — kunlik xabar\n"
        "/remind_every 6 — vazifa eslatmasi\n"
        "/add_person Ism chat_id soat Mavzu | /people | /send_now id\n"
        "/img matn — rasm yasash (rasm tashlab /img matn — tahrirlash)"
    )


@dp.message(Command("tasks"))
async def cmd_tasks(m: types.Message):
    if ok(m.from_user.id if m.from_user else 0):
        await m.answer(handle_local("vazifalar") or "Bo'sh.")


@dp.message(Command("digest"))
async def cmd_digest(m: types.Message):
    if not ok(m.from_user.id if m.from_user else 0):
        return
    parts = (m.text or "").split()
    if len(parts) < 2 or not re.match(r"^([01]?\d|2[0-3]):([0-5]\d)$", parts[1]):
        await m.answer("Format: /digest 08:30")
        return
    async with lock:
        st = get_state()
        st["chat_id"] = m.chat.id
        st["digest"] = parts[1]
        save_json(STATE_FILE, st)
    await m.answer(f"Kunlik xabar vaqti: {parts[1]}")


@dp.message(Command("remind_every"))
async def cmd_remind_every(m: types.Message):
    if not ok(m.from_user.id if m.from_user else 0):
        return
    parts = (m.text or "").split()
    if len(parts) < 2 or not parts[1].isdigit():
        await m.answer("Format: /remind_every 6")
        return
    async with lock:
        st = get_state()
        st["chat_id"] = m.chat.id
        st["nudge_hours"] = int(parts[1])
        st["last_nudge"] = datetime.now(TZ).timestamp()
        save_json(STATE_FILE, st)
    await m.answer(f"Oraliq soat: {parts[1]}")


@dp.message(Command("add_person"))
async def cmd_add_person(m: types.Message):
    if not ok(m.from_user.id if m.from_user else 0):
        return
    raw = (m.text or "").replace("/add_person", "", 1).strip()
    mt = re.match(r"^(\S+)\s+(-?\d+)\s+(\d+)\s*(.*)$", raw)
    if not mt:
        await m.answer("Format: /add_person Ism 123456789 24 Hol-ahvol so'rash")
        return
    async with lock:
        people = load_json(PEOPLE_FILE, [])
        pid = max([p.get("id", 0) for p in people], default=0) + 1
        people.append({
            "id": pid,
            "name": mt.group(1),
            "chat_id": int(mt.group(2)),
            "hours": max(1, int(mt.group(3))),
            "topic": mt.group(4).strip() or "Samimiy xabar",
            "last_sent": 0.0,
        })
        save_json(PEOPLE_FILE, people)
    await m.answer(f"Qo'shildi #{pid}: {mt.group(1)}")


@dp.message(Command("people"))
async def cmd_people(m: types.Message):
    if not ok(m.from_user.id if m.from_user else 0):
        return
    people = load_json(PEOPLE_FILE, [])
    if not people:
        await m.answer("Odamlarga avto-xabar ro'yxati bo'sh.")
        return
    await m.answer("\n".join(f"#{p['id']} {p['name']} ({p['chat_id']}) har {p['hours']}s: {p['topic']}" for p in people))


@dp.message(Command("send_now"))
async def cmd_send_now(m: types.Message):
    if not ok(m.from_user.id if m.from_user else 0):
        return
    parts = (m.text or "").split()
    if len(parts) < 2 or not parts[1].isdigit():
        await m.answer("Format: /send_now 1")
        return
    pid = int(parts[1])
    people = load_json(PEOPLE_FILE, [])
    p = next((x for x in people if x.get("id") == pid), None)
    if not p:
        await m.answer("Topilmadi.")
        return
    msg = await ask_ai(f"{p['name']} ga qisqa samimiy xabar yoz. Mavzu: {p['topic']}")
    await bot.send_message(int(p["chat_id"]), msg)
    await m.answer(f"Yuborildi: {msg}")


@dp.message(Command("img"))
async def cmd_img(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if not ok(uid):
        return
    prompt = (m.text or "").replace("/img", "", 1).strip() or "AI rasm"
    data = await asyncio.to_thread(make_image, prompt, last_photos.get(uid))
    last_photos[uid] = data
    await m.answer_photo(BufferedInputFile(data, filename="out.png"), caption=prompt[:100])


@dp.message(F.photo)
async def on_photo(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if not ok(uid):
        return
    buf = io.BytesIO()
    await bot.download(m.photo[-1], destination=buf)
    raw = buf.getvalue()
    last_photos[uid] = raw
    cap = (m.caption or "").strip()
    if cap:
        edited = await asyncio.to_thread(make_image, cap, raw)
        last_photos[uid] = edited
        await m.answer_photo(BufferedInputFile(edited, filename="edited.png"), caption=cap[:100])
    else:
        await m.answer("Rasm saqlandi. Tahrirlash uchun /img oq-qora yoki /img matn yozing.")


@dp.message()
async def on_text(m: types.Message):
    uid = m.from_user.id if m.from_user else 0
    if not ok(uid) or not m.text:
        return
    txt = m.text.strip()
    async with lock:
        st = get_state()
        st["chat_id"] = m.chat.id
        save_json(STATE_FILE, st)
        loc = handle_local(txt)
    if loc:
        await m.answer(loc)
        return
    histories[uid].append(f"User: {txt}")
    ans = await ask_ai("\n".join(histories[uid]))
    histories[uid].append(f"Bot: {ans}")
    await m.answer(ans[:4000])


async def scheduler():
    await asyncio.sleep(5)
    while True:
        try:
            now = datetime.now(TZ)
            now_s, day_s, hm_s, ts = now.strftime("%Y-%m-%d %H:%M"), now.strftime("%Y-%m-%d"), now.strftime("%H:%M"), now.timestamp()
            out_msgs = []
            async with lock:
                st = get_state()
                changed = False
                for r in st["reminders"]:
                    if not r.get("sent") and r.get("run_at", "") <= now_s:
                        r["sent"] = True
                        changed = True
                        out_msgs.append(f"Eslatma: {r['text']}")
                if hm_s == st.get("digest") and st.get("last_digest") != day_s:
                    st["last_digest"] = day_s
                    changed = True
                    tasks = load_json(TASKS_FILE, [])
                    out_msgs.append("Bugungi vazifalar:\n" + "\n".join(f"{i+1}. {t}" for i, t in enumerate(tasks)) if tasks else "Bugungi vazifalar bo'sh.")
                nh = int(st.get("nudge_hours") or 0)
                if nh > 0 and (ts - float(st.get("last_nudge") or 0.0)) >= nh * 3600:
                    tasks = load_json(TASKS_FILE, [])
                    if tasks:
                        st["last_nudge"] = ts
                        changed = True
                        out_msgs.append("Bajarilmagan vazifalar:\n" + "\n".join(f"{i+1}. {t}" for i, t in enumerate(tasks)))
                if changed:
                    save_json(STATE_FILE, st)
                cid = st.get("chat_id")
                people = load_json(PEOPLE_FILE, [])

            if cid:
                for msg in out_msgs:
                    await bot.send_message(int(cid), msg)

            for p in people:
                if (ts - float(p.get("last_sent") or 0.0)) >= max(1, int(p.get("hours") or 24)) * 3600:
                    p_msg = await ask_ai(f"{p['name']} ga qisqa samimiy xabar yoz. Mavzu: {p['topic']}")
                    try:
                        await bot.send_message(int(p["chat_id"]), p_msg)
                        async with lock:
                            ps = load_json(PEOPLE_FILE, [])
                            for x in ps:
                                if x.get("id") == p.get("id"):
                                    x["last_sent"] = ts
                            save_json(PEOPLE_FILE, ps)
                    except Exception:
                        pass
        except Exception:
            pass
        await asyncio.sleep(20)


async def keep_alive():
    if not RENDER_EXTERNAL_URL:
        return
    await asyncio.sleep(60)
    async with ClientSession() as s:
        while True:
            try:
                async with s.get(RENDER_EXTERNAL_URL.rstrip("/") + "/", timeout=15):
                    pass
            except Exception:
                pass
            await asyncio.sleep(600)


async def main():
    app = web.Application()
    app.router.add_get("/", lambda r: web.Response(text="OK"))
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", int(os.getenv("PORT", 8080))).start()
    asyncio.create_task(scheduler())
    asyncio.create_task(keep_alive())
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
                    
