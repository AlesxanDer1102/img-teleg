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
from telegram.constants import FileSizeLimit
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from bot.intent import detect_platform
from bot.pairing import FilePairBuffer, UnsupportedFileError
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

API_BASE_URL = (os.environ.get("TELEGRAM_API_BASE_URL") or "").strip().rstrip("/")
LOCAL_MODE = bool(API_BASE_URL)

# How long a lone JPEG waits for its DNG before the edit runs on the JPEG alone.
# 0 starts immediately — the right setting when you only ever send JPEGs, since
# otherwise every photo pays the wait for a sibling that is never coming.
# A negative value restores the original behaviour: wait indefinitely.
SOLO_JPEG_SECONDS = float(os.environ.get("SOLO_JPEG_SECONDS", 20))

sessions: dict[int, EditingSession] = {}
pairs = FilePairBuffer()
_solo_tasks: dict[tuple[int, str], asyncio.Task] = {}

WELCOME = (
    "Enviame el DNG y el JPEG de Expert RAW *como archivo* (no como foto), "
    "uno tras otro. Los emparejo por nombre y te devuelvo variantes para elegir."
)

TOO_BIG = (
    "⚠️ {name} pesa {size:.1f} MB y la Bot API de Telegram no deja que un bot "
    "descargue mas de {limit:.0f} MB.\n\n"
    "Opciones: correr un servidor Bot API local (ver README), o mandarme solo "
    "el JPEG y editar sobre el."
)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(WELCOME)


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    document = update.message.document

    size = document.file_size or 0
    if not LOCAL_MODE and size > CLOUD_DOWNLOAD_LIMIT:
        await update.message.reply_text(TOO_BIG.format(
            name=document.file_name,
            size=size / 1_000_000,
            limit=CLOUD_DOWNLOAD_LIMIT / 1_000_000,
        ))
        return

    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    local_path = INCOMING_DIR / document.file_name

    # In local mode `file_path` is a path on this machine, so download_to_drive
    # copies it instead of fetching it over HTTP.
    telegram_file = await document.get_file()
    await telegram_file.download_to_drive(local_path)

    try:
        pair = pairs.offer(chat_id, local_path)
    except UnsupportedFileError as exc:
        await update.message.reply_text(f"⚠️ {exc}")
        return

    if pair is None:
        is_jpeg = local_path.suffix.lower() != ".dng"
        if not is_jpeg or SOLO_JPEG_SECONDS < 0:
            await update.message.reply_text("Recibido. Esperando el archivo hermano...")
            return

        if SOLO_JPEG_SECONDS == 0:
            jpeg = pairs.take_solo_jpeg(chat_id, local_path.stem)
            await update.message.reply_text("📷 Recibido. Analizando...")
            await _run_session(update, chat_id, jpeg, jpeg, jpeg_only=True)
            return

        await update.message.reply_text(
            f"Recibido. Espero el DNG {SOLO_JPEG_SECONDS:.0f}s; "
            "si no llega, edito sobre el JPEG."
        )
        _schedule_solo(update, chat_id, local_path.stem)
        return

    pending = _solo_tasks.pop((chat_id, pair.stem), None)
    if pending:
        pending.cancel()  # the DNG beat the timer

    await update.message.reply_text("📷 Par completo. Analizando...")
    await _run_session(update, chat_id, pair.dng, pair.jpeg)


def _schedule_solo(update: Update, chat_id: int, stem: str) -> None:
    """Start the JPEG-only fallback unless the DNG shows up first.

    The task is fire-and-forget but held in `_solo_tasks` so a completed pair
    can cancel it, and so the loop keeps a strong reference (a bare
    create_task() can be garbage-collected mid-flight).
    """
    key = (chat_id, stem)
    existing = _solo_tasks.get(key)
    if existing and not existing.done():
        return

    async def wait_then_run() -> None:
        try:
            await asyncio.sleep(SOLO_JPEG_SECONDS)
            jpeg = pairs.take_solo_jpeg(chat_id, stem)
            if jpeg is None:
                return  # the DNG arrived and the pair already ran
            await update.message.reply_text(
                "⏱️ Sin DNG. Edito sobre el JPEG (8 bits, menos margen)."
            )
            await _run_session(update, chat_id, jpeg, jpeg, jpeg_only=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("solo-JPEG fallback failed for chat %s", chat_id)
        finally:
            _solo_tasks.pop(key, None)

    _solo_tasks[key] = asyncio.create_task(wait_then_run())


async def _run_session(update: Update, chat_id: int, raw: Path, jpeg: Path,
                       jpeg_only: bool = False) -> None:
    """Analysis and rendering are CPU-bound, so they run off the event loop."""
    # Swapping the decoder is the whole difference: the workflow above it does
    # not know or care whether the pixels came from a DNG or from the JPEG.
    deps = AgentDeps.default(jpeg_fallback=jpeg, force_jpeg=jpeg_only)
    session = EditingSession(raw, jpeg, deps=deps)
    sessions[chat_id] = session

    try:
        await asyncio.to_thread(session.run_analysis_and_recipe)
        await update.message.reply_text("🔄 Generando variantes...")
        variants = await asyncio.to_thread(session.render_variants)
    except Exception as exc:
        logger.exception("session failed for chat %s", chat_id)
        await update.message.reply_text(f"❌ No pude procesar la foto: {exc}")
        return

    if getattr(deps.decoder, "used_fallback", False):
        await update.message.reply_text(
            "ℹ️ No pude leer el DNG (formato no soportado por el decodificador), "
            "asi que edite sobre el JPEG."
        )

    await _send_album(update, variants)
    await update.message.reply_text(
        "Elegi una variante:",
        reply_markup=_keyboard("select", session.variant_names()),
    )


async def _send_album(update: Update, variants: dict[str, Path]) -> None:
    media, handles = [], []
    try:
        for name, path in variants.items():
            handle = open(path, "rb")
            handles.append(handle)
            media.append(InputMediaPhoto(handle, caption=name))
        await update.message.reply_media_group(media)
    finally:
        for handle in handles:
            handle.close()


async def handle_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    chat_id = query.message.chat_id
    session = sessions.get(chat_id)
    if session is None:
        await query.message.reply_text("Sesion expirada, enviame la foto de nuevo.")
        return

    action, value = query.data.split(":", 1)

    if action == "select":
        context.chat_data["selected_variant"] = value
        await query.message.reply_text(
            f"Variante '{value}' seleccionada. Escribi un ajuste (ej: 'mas calida') "
            "o elegi plataforma:",
            reply_markup=_keyboard("export", sorted(PLATFORM_PRESETS)),
        )
        return

    if action == "export":
        variant = context.chat_data.get("selected_variant")
        if variant is None:
            await query.message.reply_text("Elegi primero una variante.")
            return
        await _deliver(query.message, session.finalize_for_platform, variant, value)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    session = sessions.get(chat_id)
    variant = context.chat_data.get("selected_variant")

    if session is None or variant is None:
        await update.message.reply_text("Primero enviame una foto y elegi una variante.")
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
        await update.message.reply_text(f"📐 Exportando para {request.platform}...")
        await _deliver(update.message, session.finalize_for_platform,
                       variant, request.platform)
        return

    await update.message.reply_text("🔄 Reajustando...")
    await _deliver(update.message, session.adjust_and_rerender, variant, text)


async def _deliver(message, action, *args) -> None:
    """Run a blocking render and send the result, reporting failures in chat."""
    try:
        path = await asyncio.to_thread(action, *args)
    except (NotRenderedError, UnknownVariantError) as exc:
        await message.reply_text(f"⚠️ {exc}")
        return
    except Exception as exc:
        logger.exception("render failed")
        await message.reply_text(f"❌ Fallo el render: {exc}")
        return

    with open(path, "rb") as handle:
        await message.reply_document(handle, filename=path.name)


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
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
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
