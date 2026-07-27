"""Telegram adapter: I/O only, no editing logic.

Every decision lives in orchestrator.py. This file downloads files, calls the
session, and pushes bytes back to the chat.
"""
import asyncio
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaPhoto,
    Update,
)
from telegram.constants import FileSizeLimit, MessageLimit
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from bot.intent import detect_platform
from orchestrator import AgentDeps, EditingSession, NotRenderedError, UnknownVariantError
from pipeline.export import PLATFORM_PRESETS

load_dotenv()

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
)
logger = logging.getLogger("foto-agente")

INCOMING_DIR = Path(os.environ.get("OUTPUT_DIR", "outputs")) / "incoming"

# A bot on the cloud Bot API cannot download a file larger than this, no matter
# that Telegram accepted the upload — get_file() fails before any byte moves.
# A 12 MP Expert RAW DNG is typically 25-35 MB, so this is the normal case, not
# the edge case. Pointing TELEGRAM_API_BASE_URL at a local Bot API server lifts
# the limit entirely and turns the download into a local file copy.
CLOUD_DOWNLOAD_LIMIT = int(FileSizeLimit.FILESIZE_DOWNLOAD)
CAPTION_LIMIT = int(MessageLimit.CAPTION_LENGTH)

API_BASE_URL = (os.environ.get("TELEGRAM_API_BASE_URL") or "").strip().rstrip("/")
LOCAL_MODE = bool(API_BASE_URL)

JPEG_SUFFIXES = frozenset({".jpg", ".jpeg"})

# Rendering holds the decoded frame plus about seven working copies — measured
# at 4.1 GB peak for a 50 MP photo. Two users rendering at once would exceed the
# machine before either finished, so the heavy stage is serialised. Sessions
# themselves stay concurrent; only the pixel work queues.
MAX_CONCURRENT_RENDERS = max(1, int(os.environ.get("MAX_CONCURRENT_RENDERS", 1)))
_render_slot = asyncio.Semaphore(MAX_CONCURRENT_RENDERS)

sessions: dict[int, EditingSession] = {}

WELCOME = (
    "📷 *Editor de fotos*\n\n"
    "Mandame una foto JPG y te devuelvo 6 ediciones para elegir: "
    "⭐ 3 recomendadas y 🔀 3 con otro enfoque.\n\n"
    "*Como funciona:*\n"
    "1. Envialа *como archivo* si podes — asi Telegram no la recomprime.\n"
    "2. Te pregunto si buscas algo puntual. Podes decirmelo o dejarmelo a mi.\n"
    "3. Elegis una, la retocas con botones o escribiendome, "
    "y me pedis el formato final.\n\n"
    "Atajo: si ya sabes que queres, escribilo en el epigrafe de la foto."
)

RAW_NOT_SUPPORTED = (
    "⚠️ Por ahora trabajo solo con JPG.\n\n"
    "El DNG de Expert RAW usa compresion JPEG XL, que el decodificador de este "
    "equipo no puede leer. Mandame el JPG que la camara guarda junto al RAW."
)

UNSUPPORTED = "⚠️ No puedo con {name}. Mandame una foto JPG."

TOO_BIG = (
    "⚠️ {name} pesa {size:.1f} MB y la Bot API de Telegram no deja que un bot "
    "descargue mas de {limit:.0f} MB."
)

# Button label -> the instruction sent to the recipe model. Phrased the way a
# person would say it, because that is what the model reads best.
QUICK_TWEAKS = {
    "🔥 Mas calida": "hacela mas calida",
    "❄️ Mas fria": "hacela mas fria",
    "◐ Mas contraste": "subile el contraste",
    "○ Mas suave": "bajale el contraste y suavizala",
    "🎞️ Mas film": "mas look de pelicula, negros lavados y grano",
    "✨ Mas limpia": "sacale el grano y el virado, dejala limpia",
    "🌑 Mas oscura": "hacela mas oscura y dramatica",
    "☀️ Mas luminosa": "hacela mas luminosa y aireada",
}


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(WELCOME, parse_mode="Markdown")


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """A JPG sent as a file: full quality, no Telegram recompression."""
    document = update.message.document
    name = document.file_name or "archivo"
    suffix = Path(name).suffix.lower()

    if suffix == ".dng":
        await update.message.reply_text(RAW_NOT_SUPPORTED)
        return
    if suffix not in JPEG_SUFFIXES:
        await update.message.reply_text(UNSUPPORTED.format(name=name))
        return

    size = document.file_size or 0
    if not LOCAL_MODE and size > CLOUD_DOWNLOAD_LIMIT:
        await update.message.reply_text(TOO_BIG.format(
            name=name, size=size / 1_000_000,
            limit=CLOUD_DOWNLOAD_LIMIT / 1_000_000,
        ))
        return

    path = await _download(document, name, update.effective_chat.id)
    await _begin(update, path, update.message.caption, context)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """A compressed photo. Accepted, because refusing it is worse UX.

    Telegram has already recompressed it by the time it reaches us, so the
    editing headroom is lower — worth saying once, not worth blocking on.
    """
    photo = update.message.photo[-1]  # the largest size Telegram kept
    path = await _download(photo, f"{photo.file_unique_id}.jpg",
                           update.effective_chat.id)

    await update.message.reply_text(
        "ℹ️ Llego comprimida por Telegram. Para mas calidad, mandala como archivo."
    )
    await _begin(update, path, update.message.caption, context)


async def _download(media, filename: str, chat_id: int) -> Path:
    """Save an incoming file under a per-chat directory.

    Phone filenames are not unique across people — two users sending their own
    `IMG_1234.jpg` would land on the same path and overwrite each other's photo
    mid-session. The chat id is the only identifier guaranteed distinct.
    """
    target_dir = INCOMING_DIR / str(chat_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / Path(filename).name

    telegram_file = await media.get_file()
    # In local mode `file_path` is a path on this machine, so this copies it
    # instead of fetching it over HTTP.
    await telegram_file.download_to_drive(target)
    return target


BRIEF_PROMPT = (
    "📷 Recibida.\n\n"
    "*¿Buscás algo en particular?* Escribímelo y apunto todas las ediciones "
    "a eso. Por ejemplo:\n"
    "• _algo oscuro y dramatico_\n"
    "• _calido, tipo film viejo_\n"
    "• _limpio y luminoso_\n"
    "• _blanco y negro con mucho contraste_\n"
    "• _que resalte para vender el producto_\n\n"
    "Es opcional: si no, propongo yo mirando la escena."
)


async def _begin(update: Update, path: Path, brief: str | None,
                 context: ContextTypes.DEFAULT_TYPE) -> None:
    """Start now if the user already said what they want, otherwise ask.

    The brief used to be reachable only through the photo caption, which meant
    most people never discovered it. Asking makes the capability visible; the
    skip button keeps it from becoming a toll on anyone who just wants results.
    """
    if brief and brief.strip():
        await _launch(update, path, brief, context)
        return

    context.chat_data["pending_photo"] = str(path)
    await update.message.reply_text(
        BRIEF_PROMPT,
        parse_mode="Markdown",
        reply_markup=InlineKeyboardMarkup([[
            InlineKeyboardButton("✨ Propone vos", callback_data="brief:skip")
        ]]),
    )


async def _launch(update: Update, path: Path, brief: str | None,
                  context: ContextTypes.DEFAULT_TYPE) -> None:
    # `effective_message` rather than `message`: this is reached from a button
    # press too, and on a callback update `message` is None.
    message = update.effective_message
    context.chat_data.pop("pending_photo", None)
    note = f'\n🎯 Apunto a: "{brief.strip()}"' if brief and brief.strip() else ""
    await message.reply_text(f"🔎 Analizando la escena...{note}")
    await _run_session(message, update.effective_chat.id, path, path,
                       jpeg_only=True, brief=brief)


async def _run_session(message, chat_id: int, raw: Path, jpeg: Path,
                       jpeg_only: bool = False, brief: str | None = None) -> None:
    """Analysis and rendering are CPU-bound, so they run off the event loop.

    Takes a message rather than an Update: it is reached from a text message
    and from a button press, and only the message is common to both.
    """
    # Swapping the decoder is the whole difference: the workflow above it does
    # not know or care whether the pixels came from a DNG or from the JPEG.
    deps = AgentDeps.default(jpeg_fallback=jpeg, force_jpeg=jpeg_only)
    session = EditingSession(raw, jpeg, deps=deps)
    sessions[chat_id] = session

    try:
        await asyncio.to_thread(session.run_analysis_and_recipe, None, brief)
        await message.reply_text("🔄 Generando variantes...")
        async with _render_slot:
            variants = await asyncio.to_thread(session.render_variants)
    except Exception as exc:
        logger.exception("session failed for chat %s", chat_id)
        await message.reply_text(f"❌ No pude procesar la foto: {exc}")
        return

    if getattr(deps.decoder, "used_fallback", False):
        await message.reply_text(
            "ℹ️ No pude leer el DNG (formato no soportado por el decodificador), "
            "asi que edite sobre el JPEG."
        )

    await _send_album(message, variants, session)

    counts = session.group_counts()
    summary = (
        f"⭐ {counts.get('recomendada', 0)} recomendadas y "
        f"🔀 {counts.get('alternativa', 0)} con otro enfoque."
        if counts else f"Ahi van {len(variants)} ediciones."
    )
    session.record_usage()
    logger.info("chat %s | %s", chat_id, session.usage_summary().replace("\n", " | "))

    await message.reply_text(
        f"{summary}\nToca la que mas te guste para seguir trabajando sobre ella:",
        reply_markup=_keyboard("select", session.variant_names()),
    )


async def _send_album(message, variants: dict[str, Path],
                      session: EditingSession | None = None) -> None:
    """Send the previews, captioning each with why that look was chosen.

    The model already writes a `rationale` per variant and it used to be
    discarded — which left the user picking between names alone.
    """
    media, handles = [], []
    try:
        for name, path in variants.items():
            handle = open(path, "rb")
            handles.append(handle)
            media.append(InputMediaPhoto(handle, caption=_caption(session, name)))
        await message.reply_media_group(media)
    finally:
        for handle in handles:
            handle.close()


GROUP_BADGE = {"recomendada": "⭐ Recomendada", "alternativa": "🔀 Otro enfoque"}


def _caption(session: EditingSession | None, name: str) -> str:
    if session is None:
        return name
    try:
        variant = session.variant(name)
    except UnknownVariantError:
        return name

    badge = GROUP_BADGE.get(str(variant.get("group", "")).strip().lower())
    rationale = str(variant.get("rationale", "")).strip()

    head = f"{badge} · {name}" if badge else name
    return (f"{head}\n{rationale}" if rationale else head)[:CAPTION_LIMIT]


async def handle_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    chat_id = query.message.chat_id
    action, value = query.data.split(":", 1)

    # Handled before the session lookup: at this point there is no session yet,
    # only a photo waiting to be told what to aim for.
    if action == "brief":
        pending = context.chat_data.get("pending_photo")
        if not pending:
            await query.message.reply_text("Mandame una foto para empezar.")
            return
        await _launch(update, Path(pending), None, context)
        return

    session = sessions.get(chat_id)
    if session is None:
        await query.message.reply_text("Sesion expirada, enviame la foto de nuevo.")
        return

    if action == "ask":
        if context.chat_data.get("selected_variant") is None:
            await query.message.reply_text("Elegi primero una variante.")
            return
        await _ask_format(query.message)
        return

    if action == "select":
        context.chat_data["selected_variant"] = value
        await _offer_next_step(query.message, value)
        return

    if action == "tweak":
        variant = context.chat_data.get("selected_variant")
        if variant is None:
            await query.message.reply_text("Elegi primero una variante.")
            return
        await _apply_adjustment(query.message, session, context, variant, value)
        return

    if action == "export":
        variant = context.chat_data.get("selected_variant")
        if variant is None:
            await query.message.reply_text("Elegi primero una variante.")
            return
        await query.message.reply_text(f"📐 Exportando en {value}...")
        await _deliver(query.message, session.finalize_for_platform, variant, value)


async def _offer_next_step(message, variant: str) -> None:
    """One message that says what can be done now, with the shortcuts to do it."""
    await message.reply_text(
        f"✅ Elegiste *{variant}*.\n\n"
        "Podes retocarla con un toque rapido, escribirme el cambio en tus "
        "palabras (_\"mas calida\"_, _\"bajale el grano\"_, _\"mas dramatica\"_), "
        "o pedirme ya el formato final.",
        parse_mode="Markdown",
        reply_markup=_tweak_keyboard(),
    )


def _tweak_keyboard() -> InlineKeyboardMarkup:
    """The adjustments people ask for most, two per row to stay readable."""
    rows, row = [], []
    for label, instruction in QUICK_TWEAKS.items():
        row.append(InlineKeyboardButton(label, callback_data=f"tweak:{instruction}"))
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    rows.append([InlineKeyboardButton("📐 Elegir formato", callback_data="ask:format")])
    return InlineKeyboardMarkup(rows)


async def _apply_adjustment(message, session: EditingSession, context,
                            variant: str, instruction: str) -> None:
    """Re-render one variant, then ask for the format instead of delivering.

    The adjusted frame is a preview, not the deliverable: showing it and then
    asking keeps the user in control of the crop, which they may well want
    different from the one they were looking at.
    """
    await message.reply_text(f"🔄 Aplicando: {instruction}")
    try:
        async with _render_slot:
            path = await asyncio.to_thread(session.adjust_and_rerender,
                                           variant, instruction)
    except (NotRenderedError, UnknownVariantError) as exc:
        await message.reply_text(f"⚠️ {exc}")
        return
    except Exception as exc:
        logger.exception("adjustment failed")
        await message.reply_text(f"❌ Fallo el ajuste: {exc}")
        return

    with open(path, "rb") as handle:
        await message.reply_photo(handle, caption=f"{variant} · {instruction}")

    context.chat_data["last_instruction"] = instruction
    await _ask_format(message)


async def _ask_format(message) -> None:
    await message.reply_text(
        "¿En que formato lo querés? Tambien podes seguir ajustando.",
        reply_markup=_keyboard("export", sorted(PLATFORM_PRESETS)),
    )


async def gasto(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/gasto — what this photo has consumed so far."""
    session = sessions.get(update.effective_chat.id)
    if session is None:
        await update.message.reply_text("No hay ninguna foto en curso.")
        return
    await update.message.reply_text(f"📊 {session.usage_summary()}")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id

    # A photo is waiting on an answer, so this message is that answer — it has
    # to be read as the brief before anything else looks at it.
    pending = context.chat_data.get("pending_photo")
    if pending:
        await _launch(update, Path(pending), update.message.text, context)
        return

    session = sessions.get(chat_id)
    variant = context.chat_data.get("selected_variant")

    if session is None:
        await update.message.reply_text(
            "Mandame una foto JPG para empezar. Podes decirme en el mismo "
            "mensaje que buscas, o te pregunto yo."
        )
        return

    if variant is None:
        await update.message.reply_text(
            "Elegi primero una de las variantes de arriba.",
            reply_markup=_keyboard("select", session.variant_names()),
        )
        return

    text = update.message.text

    # "para instagram story" is a crop, not a colour change — routing it to the
    # recipe model asks the wrong question and costs a full render.
    request = detect_platform(text)
    if request is not None:
        if request.platform is None:
            await update.message.reply_text(
                f"¿Que formato de {request.family}?",
                reply_markup=_keyboard("export", request.options),
            )
            return
        await update.message.reply_text(f"📐 Exportando en {request.platform}...")
        await _deliver(update.message, session.finalize_for_platform,
                       variant, request.platform)
        return

    await _apply_adjustment(update.message, session, context, variant, text)


async def _deliver(message, action, *args) -> None:
    """Run a blocking render and send the result, reporting failures in chat."""
    try:
        async with _render_slot:
            path = await asyncio.to_thread(action, *args)
    except (NotRenderedError, UnknownVariantError) as exc:
        await message.reply_text(f"⚠️ {exc}")
        return
    except Exception as exc:
        logger.exception("render failed")
        await message.reply_text(f"❌ Fallo el render: {exc}")
        return

    # Sent as a document: a photo would be recompressed by Telegram, which is
    # exactly the quality the export just worked to preserve.
    with open(path, "rb") as handle:
        await message.reply_document(
            handle, filename=path.name,
            caption="Listo. Podes seguir ajustando o pedir otro formato.",
        )


def _keyboard(action: str, values) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton(value, callback_data=f"{action}:{value}")]
         for value in values]
    )


def _build_application(token: str) -> Application:
    """Wire the client, pointing it at a local Bot API server when configured.

    `local_mode` is what removes the download ceiling: the server writes each
    incoming file to its own disk and reports that path, so the bot copies the
    file locally instead of pulling it through the 20 MB HTTP endpoint.
    """
    builder = Application.builder().token(token)
    if LOCAL_MODE:
        builder = (
            builder
            .base_url(f"{API_BASE_URL}/bot")
            .base_file_url(f"{API_BASE_URL}/file/bot")
            .local_mode(True)
        )
    return builder.build()


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set — copy .env.example to .env")

    app = _build_application(token)
    app.add_handler(CommandHandler(["start", "ayuda", "help"], start))
    app.add_handler(CommandHandler(["gasto", "usage"], gasto))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(CallbackQueryHandler(handle_button))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    if LOCAL_MODE:
        logger.info("local Bot API server at %s — no download size limit", API_BASE_URL)
    else:
        logger.info(
            "cloud Bot API — documents over %.0f MB cannot be downloaded",
            CLOUD_DOWNLOAD_LIMIT / 1_000_000,
        )

    logger.info("polling started")
    app.run_polling()


if __name__ == "__main__":
    main()
