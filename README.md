# Agente de Edición Fotográfica Contextual

Telegram bot that takes a Samsung Expert RAW pair (DNG + JPEG), reads the scene
with Claude vision, proposes several editorially distinct edits, and exports the
chosen one for a target platform.

Implementation of `agente-edicion-fotografica-desarrollo.md`.

## Architecture

The dependency rule: **the application layer never imports an SDK.**

```
bot/telegram_bot.py        I/O adapter — downloads files, sends photos
        │
orchestrator.py            application layer — the workflow, depends on ports.py only
        │
        ├── ports.py                        SceneClassifier · RecipeGenerator · RawDecoder · FaceDetector
        │
        ├── vision/context_analyzer.py      adapter → Claude vision  (+ pure image statistics)
        ├── decision_engine/
        │     ├── llm_orchestrator.py       adapter → Claude messages
        │     └── schema.py                 pure — clamps every number before it touches a pixel
        └── pipeline/
              ├── raw_loader.py             adapter → rawpy (+ JPEG fallback decoder)
              ├── subject_masks.py          adapter → mediapipe (+ pure mask math)
              ├── adjustments.py            pure pixel math
              └── export.py                 pure crop geometry + file write
```

`AgentDeps` wires the concrete adapters in one place. Every heavy import
(`anthropic`, `rawpy`, `mediapipe`) happens inside the adapter that needs it, so
the whole decision layer imports and tests with no API key and no native wheel.

## Setup

```bash
python -m venv venv
venv\Scripts\activate                  # Linux/macOS: source venv/bin/activate
pip install -r requirements-dev.txt
python scripts/fetch_models.py         # 230 KB face detection model
cp .env.example .env                   # fill ANTHROPIC_API_KEY + TELEGRAM_BOT_TOKEN
python -m bot.telegram_bot
```

From the phone: send the DNG and the JPEG **as documents**, not as photos, so
Telegram does not recompress them. They are paired by filename.

## The conversation

```
send a JPG
     │
     ├─ with a caption ──────────────┐
     │                               │
     └─ without ──▶ "buscas algo?" ──┤   (type it, or tap "propone vos")
                                     │
                                     ▼
                     6 edits: 3 recommended + 3 another approach,
                     each captioned with why it suits the photo
                                     │
                                tap one
                                     │
                   ┌─────────────────┼─────────────────┐
              quick tweak       type a change      ask a format
              (buttons)         ("mas calida")           │
                   └─────────────────┴──────────────▶ format ──▶ file
```

**The brief is offered, not hidden.** A photo with no caption gets asked what
you are after, with a button to skip — the capability was previously reachable
only through the caption, which meant most people never found it. Either way it
stays optional.

**Two groups, both good.** The prompt asks for the model's best reading of the
photo *and* a deliberately different editorial path, stated to be an equally
valid alternative rather than filler. Asking for two roles produces more spread
than asking for six variants that merely differ.

**A tweak never ends the flow.** Adjusting re-renders and shows a preview, then
asks which format you want — the crop you finally need is rarely the one you
were looking at while tuning colour.

**JPG only, for now.** A DNG gets a plain explanation instead of silence: this
phone writes JPEG XL compressed RAW that the bundled LibRaw cannot decode.
`bot/pairing.py` keeps the DNG+JPEG pairing logic, dormant, for when that
changes. Photos sent compressed are accepted too, with a note that sending as a
file preserves more quality.

## Large DNGs: the 20 MB download ceiling

The cloud Bot API lets a bot *receive* a 47.7 MB upload but only *download*
19.1 MB (`FileSizeLimit.FILESIZE_DOWNLOAD`). A 12 MP Expert RAW DNG is 25–35 MB,
so it lands in that gap: Telegram accepts it, `get_file()` refuses it, and no
byte ever reaches the pipeline. The bot now checks `file_size` up front and says
so instead of failing deep in the handler.

Running a **local Bot API server** removes the limit — it is the supported fix,
not a workaround. The server stores each incoming file on disk and reports a
local path, so `download_to_drive` copies the file instead of fetching it over
HTTP. Get an `api_id` / `api_hash` from <https://my.telegram.org>, then:

```bash
telegram-bot-api --api-id=<id> --api-hash=<hash> --local --http-port=8081 --dir=./botapi
```

Add one line to `.env` and restart the bot:

```env
TELEGRAM_API_BASE_URL=http://localhost:8081
```

The startup log states which mode is active. Two things to know: the local
server keeps its own copy of every file under `--dir` (the bot copies rather
than moves, so prune that directory), and the server must run on the same
machine as the bot, since the handoff is a filesystem path.

Leave the variable unset to use the cloud API — the pipeline itself is
unchanged either way.

## Tests

```bash
pytest                                 # everything
pytest tests/steps                     # BDD scenarios only
pytest --cov=. --cov-report=term-missing
```

Three layers:

| Layer | Location | What it proves |
|---|---|---|
| BDD | `tests/features/*.feature` + `tests/steps/` | The behaviour you would describe to a person |
| Unit | `tests/unit/` | Pixel math, crop geometry, clamping, parsing |
| Integration | `tests/integration/` | The adapters really satisfy the ports |

Only the LLM transport is faked. The pixel pipeline, the export and the
mediapipe adapter run for real.

## Deviations from the plan, and why

| Plan | Here | Reason |
|---|---|---|
| `anthropic.Anthropic()` at module import | Lazy client property | Importing the module required an API key, so nothing downstream was testable |
| `open("config/...")` at module import | Absolute path, lazily cached | Broke whenever the process ran from another directory |
| `requirements.txt` without `exifread` | Added | `raw_loader.py` imports it — ImportError on first run |
| `mp.solutions.face_detection` | mediapipe Tasks API | The `solutions` API no longer exists in mediapipe 0.10.30+ |
| `opencv-python` | `opencv-contrib-python` | mediapipe depends on contrib; installing both puts two `cv2` on the path |
| White balance as a channel *offset* | Channel *gain* | An offset lifts true black, washing shadows into a colour haze |
| Saturation via a uint8 round trip | float32 HSV | Quantised the 16-bit RAW back down to 256 levels |
| `vibrance` folded into `saturation * 0.5` | Weighted by `(1 - s)` | That is what vibrance means: it spares already-saturated colour |
| `vignette` / `grain` in the range table, unimplemented | Implemented | The model was being asked for parameters nothing consumed |
| Pairing by arrival order | Pairing by filename | Two photos sent back to back could be crossed |
| Variant name used directly as a filename | Slugified | `"Cálida / Nostálgica"` is not a valid filename |
| Blocking calls in async handlers | `asyncio.to_thread` | A 20 s render froze the whole bot |
| `open(path, "rb")` never closed | Context managers | Leaked a handle per photo sent |

## Known limits

- `python -m bot.telegram_bot` has not been run against the live Telegram API —
  the module imports cleanly and the logic below it is covered, but the
  round trip is unverified.
- No DNG has been decoded end to end; `RawpyDecoder` is covered by contract, not
  by a real Expert RAW file. `JpegFallbackDecoder` is the escape hatch the plan
  asked for if Linear DNG banding shows up.
- Session state is in memory and dies with the process.
- The tuning constants in `adjustments.py` (`TONE_STRENGTH`, `WB_STRENGTH`,
  `GRAIN_SIGMA`) are starting points. Compare against edits you like and move them.
