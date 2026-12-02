from pathlib import Path

# =====================================
# DIRECTORIOS
# =====================================

BASE = Path(__file__).resolve().parent

AUDIO_DIR = BASE / "audio"
VOICE_DIR = BASE / "voices"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# IDIOMAS DISPONIBLES
# =====================================

LANGUAGES = {
    "1": {
        "name": "Alemán",
        "code": "German",
        "model": "profesor-aleman",
        "whisper": "German",
        "voice": "de_DE-thorsten-medium.onnx",
        "greeting": "Bereit.",
    },
    "2": {
        "name": "Inglés",
        "code": "English",
        "model": "profesor-ingles",
        "whisper": "English",
        "voice": "en_US-ryan-medium.onnx",
        "greeting": "Ready.",
    },
    "3": {
        "name": "Japonés",
        "code": "Japanese",
        "model": "profesor-japones",
        "whisper": "Japanese",
        "voice": "ja_JP-hi_fi_captain-medium.onnx",
        "greeting": "準備完了。",
    },
}

# =====================================
# CONFIGURACIÓN DE OLLAMA
# =====================================

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"

OLLAMA_KEEP_ALIVE = -1
OLLAMA_TIMEOUT = 300

# =====================================
# CONFIGURACIÓN DE WHISPER
# =====================================

WHISPER_REPO = "mlx-community/whisper-large-v3-turbo"

WHISPER_MODEL_DIR = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--mlx-community--whisper-large-v3-turbo"
    / "snapshots"
)

# =====================================
# DISPOSITIVOS DE AUDIO
# =====================================

INPUT_DEVICE_NAME = "Micrófono externo"
OUTPUT_DEVICE_NAME = "Auriculares externos"


# =====================================
# OBTENER CONFIGURACIÓN DEL IDIOMA
# =====================================


def get_language_config(option):

    if option not in LANGUAGES:
        raise ValueError("Opción de idioma no válida.")

    language = LANGUAGES[option].copy()

    language["voice_path"] = VOICE_DIR / language["voice"]

    return language
