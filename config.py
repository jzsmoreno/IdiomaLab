from pathlib import Path

# =====================================
# DIRECTORIOS
# =====================================

BASE = Path(__file__).resolve().parent

AUDIO_DIR = BASE / "audio"
VOICE_DIR = BASE / "voices"
KNOWLEDGE_DIR = BASE / "conocimientos"
GRAPH_FILE = KNOWLEDGE_DIR / "grafo.json"
KNOWLEDGE_STATE_FILE = KNOWLEDGE_DIR / "estado.json"
RESOURCES_DIR = BASE / "recursos"
STOPWORDS_FILE = RESOURCES_DIR / "stopwords.json"
PROMPTS_FILE = RESOURCES_DIR / "prompts.json"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# BIBLIOTECA DE CONOCIMIENTO
# =====================================

# El grafo está desactivado por defecto; se activa con «biblioteca activar»
KNOWLEDGE_ENABLED = False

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
OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_PS_URL = "http://localhost:11434/api/ps"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"

OLLAMA_KEEP_ALIVE = "5m"  # libera el modelo tras 5 min de inactividad
OLLAMA_UNLOAD_OTHERS = True  # descarga otros profesores si están cargados
OLLAMA_NUM_PREDICT = 250  # respuestas cortas (0 = sin límite)
OLLAMA_THINKING = False  # desactiva el razonamiento del modelo (respuestas más rápidas)
OLLAMA_TIMEOUT = 600  # segundos máximos de espera por una respuesta completa
MAX_HISTORY_CHARS = 6000  # presupuesto de caracteres del historial enviado a Ollama
MAX_HISTORY_DIALOGS = 150  # diálogos recordados por sesión antes de resumir
SUMMARY_MAX_CHARS = 1200  # tamaño máximo del resumen de la sesión
SUMMARY_NUM_PREDICT = 220  # tokens máximos al generar el resumen

# =====================================
# TRADUCCIÓN DE INSTRUCCIONES
# =====================================

TRANSLATE_INSTRUCTIONS = True  # traduce al idioma del profesor con el mismo modelo
TRANSLATOR_MODEL = ""  # vacío = usa el mismo modelo del profesor
TRANSLATOR_TIMEOUT = 60  # segundos máximos para la traducción
TRANSLATOR_NUM_PREDICT = 200  # tokens máximos de la traducción

# =====================================
# COMPROBACIÓN DEL IDIOMA
# =====================================

LANGUAGE_CHECK_MODEL = True  # comprueba el idioma con el modelo (JSON estructurado)
LANGUAGE_CHECK_NUM_PREDICT = 40  # tokens máximos de la comprobación
LANGUAGE_CHECK_TIMEOUT = 30  # segundos máximos de la comprobación

# =====================================
# PRONUNCIACIÓN (ESCUCHAR DIÁLOGOS)
# =====================================

PRONUNCIATION_SLOW_SCALE = 1.4  # --length-scale de Piper (más alto = más lento)

# =====================================
# TRADUCCIÓN DE LA RESPUESTA (AYUDA)
# =====================================

SHOW_ANSWER_TRANSLATION = True  # muestra la respuesta traducida (no se guarda)
ANSWER_TRANSLATION_NUM_PREDICT = 300  # tokens máximos de la traducción de ayuda

# Idioma al que se traducen las respuestas del profesor: "es", "en", "de" o "ja".
# None = se pregunta al iniciar (opción «Automático» = detectar en cada mensaje).
STUDENT_LANGUAGE = None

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

# None = Whisper detecta el idioma (permite hablar en español)
# "profesor" = fuerza el idioma del profesor
WHISPER_LANGUAGE = None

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
