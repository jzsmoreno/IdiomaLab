import difflib
import json
import logging
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from itertools import cycle
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import mlx_whisper
import numpy as np
import requests
import sounddevice as sd
import soundfile as sf

# =====================================
# IMPORTAR CONFIGURACIÓN
# =====================================

BASE = Path(__file__).resolve().parent.parent

if not (BASE / "config.py").exists():
    raise FileNotFoundError(f"No encuentro config.py en: {BASE}")

sys.path.insert(0, str(BASE))

from config import (
    AUDIO_DIR,
    KNOWLEDGE_DIR,
    LANGUAGES,
    get_language_config,
    WHISPER_MODEL_DIR,
    OLLAMA_URL,
    OLLAMA_GENERATE_URL,
    OLLAMA_PS_URL,
    OLLAMA_TAGS_URL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_TIMEOUT,
    OLLAMA_NUM_PREDICT,
    OLLAMA_THINKING,
    OLLAMA_UNLOAD_OTHERS,
    MAX_HISTORY_CHARS,
    MAX_HISTORY_DIALOGS,
    SUMMARY_MAX_CHARS,
    SUMMARY_NUM_PREDICT,
    STOPWORDS_FILE,
    TRANSLATE_INSTRUCTIONS,
    TRANSLATOR_MODEL,
    TRANSLATOR_TIMEOUT,
    TRANSLATOR_NUM_PREDICT,
    LANGUAGE_CHECK_MODEL,
    LANGUAGE_CHECK_NUM_PREDICT,
    LANGUAGE_CHECK_TIMEOUT,
    SHOW_ANSWER_TRANSLATION,
    ANSWER_TRANSLATION_NUM_PREDICT,
    STUDENT_LANGUAGE,
    PRONUNCIATION_SLOW_SCALE,
    WHISPER_LANGUAGE,
    INPUT_DEVICE_NAME,
    OUTPUT_DEVICE_NAME,
)

from conocimiento import (
    add_pdf,
    build_context,
    clear_graph,
    delete_pdf,
    disable,
    enable,
    export_graph,
    graph_summary,
    get_prompt,
    is_enabled,
    list_pdfs,
    load_graph,
    resolve_pdf,
    search,
)

# =====================================
# CONFIGURACIÓN GENERAL
# =====================================

AUDIO_DIR.mkdir(parents=True, exist_ok=True)

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

# =====================================
# ANIMACIONES DE LA TERMINAL
# =====================================


@contextmanager
def terminal_activity(message, *, recording=False):
    output = sys.stdout
    if not output.isatty():
        print(f"\n{message}", flush=True)
        yield
        return

    finished = Event()
    start = monotonic()
    width = max(1, shutil.get_terminal_size().columns - 1)
    drawn = 0

    def draw(frame):
        nonlocal drawn
        minutes, seconds = divmod(int(monotonic() - start), 60)
        prefix = f"{frame} REC {minutes:02d}:{seconds:02d}" if recording else frame
        line = f"{prefix}  {message}"[:width]
        output.write(f"\r{line.ljust(drawn)}")
        output.flush()
        drawn = len(line)

    def animate():
        for frame in cycle("/-\\|"):
            if finished.wait(0.12):
                break
            draw(frame)

    print(file=output)
    draw("|")
    worker = Thread(target=animate, daemon=True)
    worker.start()
    try:
        yield
    finally:
        finished.set()
        worker.join()
        output.write(f"\r{' ' * drawn}\r")
        output.flush()


# =====================================
# SELECCIÓN DE IDIOMA
# =====================================


def select_language():

    print("\n" + "=" * 45)
    print("🌍 PROFESOR PERSONAL DE IDIOMAS")
    print("=" * 45)

    print("\nSelecciona el idioma que deseas practicar:\n")

    for option, language in LANGUAGES.items():
        print(f"{option}. {language['name']}")

    print("\n0. Salir")

    while True:

        option = input("\nSelecciona una opción: ").strip()

        if option == "0":
            print("\n¡Hasta pronto!")
            return None

        if option in LANGUAGES:
            selected = get_language_config(option)

            print(f"\nIdioma seleccionado: {selected['name']}")

            return selected

        print("\nOpción no válida. Inténtalo nuevamente.")


# =====================================
# SELECCIÓN DEL IDIOMA DE TRADUCCIÓN
# =====================================

# Código de idioma del estudiante -> nombre que se muestra en pantalla
TRANSLATION_LANGUAGES = {
    "1": ("es", "Español"),
    "2": ("en", "English"),
    "3": ("de", "Deutsch"),
    "4": ("ja", "日本語"),
}

TRANSLATION_NAMES = {code: label for code, label in TRANSLATION_LANGUAGES.values()}


def select_translation_language():
    """Idioma al que se traducen las respuestas del profesor.

    Devuelve el código del idioma del estudiante ("es", "en", "de", "ja") o
    None si se deja en automático (se detecta el idioma de cada mensaje).
    """

    if STUDENT_LANGUAGE:

        code = STUDENT_LANGUAGE

        if code not in TRANSLATION_NAMES:

            print(
                f"\nAviso: STUDENT_LANGUAGE = {code!r} no es un idioma válido "
                '("es", "en", "de", "ja"). Se usará la detección automática.'
            )

            return None

        print("\n📝 Idioma de traducción (config.py): " f"{TRANSLATION_NAMES.get(code, code)}")

        return code

    print("\n" + "=" * 45)
    print("📝 IDIOMA DE TRADUCCIÓN")
    print("=" * 45)

    print("\n¿A qué idioma quieres que se traduzcan las respuestas del profesor?\n")

    for option, (_, label) in TRANSLATION_LANGUAGES.items():
        print(f"{option}. {label}")

    print("\n0. Automático (detectar el idioma de cada mensaje)")

    while True:

        option = input("\nSelecciona una opción [0]: ").strip()

        if not option or option == "0":

            print("\nTraducción: automática " "(se detecta el idioma de cada mensaje).")

            return None

        if option in TRANSLATION_LANGUAGES:

            code, label = TRANSLATION_LANGUAGES[option]

            print(f"\nTraducción al {label}.")

            return code

        print("\nOpción no válida. Inténtalo nuevamente.")


# =====================================
# LOCALIZAR MODELO WHISPER
# =====================================


def find_whisper_model():

    if not WHISPER_MODEL_DIR.exists():
        raise FileNotFoundError(f"No encuentro el modelo Whisper: {WHISPER_MODEL_DIR}")

    snapshots = [path for path in WHISPER_MODEL_DIR.iterdir() if path.is_dir()]

    if not snapshots:
        raise FileNotFoundError("No encuentro ninguna versión descargada de Whisper.")

    model_path = max(
        snapshots,
        key=lambda path: path.stat().st_mtime,
    )

    if not (model_path / "config.json").exists():
        raise FileNotFoundError(f"El modelo Whisper parece incompleto: {model_path}")

    return model_path


# =====================================
# VERIFICAR ARCHIVOS
# =====================================


def check_voice(language):

    voice = language["voice_path"]

    if not voice.exists():
        raise FileNotFoundError(
            f"No encuentro la voz Piper: {voice}\n"
            "Comprueba que hayas descargado el modelo de voz."
        )

    voice_config = Path(str(voice) + ".json")

    if not voice_config.exists():
        raise FileNotFoundError(f"No encuentro la configuración de la voz: {voice_config}")


# =====================================
# DISPOSITIVOS DE AUDIO
# =====================================


def select_audio_device(
    devices, channel_key, system_default, configured_name, label, built_in_names
):

    available = [index for index, device in enumerate(devices) if device[channel_key] > 0]

    if not available:
        raise RuntimeError(f"No se detectaron dispositivos para {label.lower()}.")

    built_in = next(
        (
            index
            for index in available
            if any(
                hint
                in devices[index]["name"]
                .casefold()
                .replace("macbook pro", "macbook")
                .replace("macbook air", "macbook")
                for hint in built_in_names
            )
        ),
        None,
    )

    configured_name = (configured_name or "").strip().casefold()
    configured = next(
        (
            index
            for index in available
            if configured_name and configured_name in devices[index]["name"].casefold()
        ),
        None,
    )

    if built_in is not None:
        default = built_in
    elif configured is not None:
        default = configured
    elif system_default in available:
        default = system_default
    else:
        default = available[0]

    if len(available) == 1:
        print(f"\nDispositivo para {label}: {devices[default]['name']}")
        return default

    print(f"\nSelecciona {label.lower()}:")
    for option, index in enumerate(available, start=1):
        suffix = " (ENTER)" if index == default else ""
        print(f"{option}. {devices[index]['name']}{suffix}")

    while True:
        choice = input("Número del dispositivo o ENTER para usar la opción sugerida: ").strip()
        if not choice:
            return default

        try:
            option = int(choice)
        except ValueError:
            option = 0

        if 1 <= option <= len(available):
            return available[option - 1]

        print("Opción no válida. Inténtalo nuevamente.")


def get_audio_devices():

    devices = sd.query_devices()
    default_input, default_output = sd.default.device

    input_device = select_audio_device(
        devices,
        "max_input_channels",
        default_input,
        INPUT_DEVICE_NAME,
        "el micrófono",
        (
            "built-in microphone",
            "internal microphone",
            "macbook microphone",
            "imac microphone",
            "micrófono integrado",
            "micrófono interno",
            "micrófono del macbook",
            "micrófono de macbook",
            "micrófono del imac",
        ),
    )

    output_device = select_audio_device(
        devices,
        "max_output_channels",
        default_output,
        OUTPUT_DEVICE_NAME,
        "la salida de audio",
        (
            "built-in output",
            "built-in speakers",
            "internal speakers",
            "macbook speakers",
            "imac speakers",
            "altavoces integrados",
            "altavoces internos",
            "altavoces del macbook",
            "altavoces de macbook",
            "bocinas integradas",
            "bocinas internas",
            "bocinas del macbook",
            "altavoces del imac",
            "bocinas del imac",
        ),
    )

    return devices, input_device, output_device


# =====================================
# COMPROBAR OLLAMA
# =====================================


def check_ollama(model):

    try:

        with terminal_activity("Comprobando conexión con Ollama..."):
            response = requests.get(
                OLLAMA_TAGS_URL,
                timeout=5,
            )

            response.raise_for_status()

        models = [item["name"] for item in response.json().get("models", [])]

        model_exists = any(name == model or name.startswith(model + ":") for name in models)

        if not model_exists:
            raise RuntimeError(
                f"No encuentro el modelo '{model}' en Ollama.\n" f"Modelos disponibles: {models}"
            )

        print("Ollama está disponible.")
        print("Modelo:", model)

    except requests.RequestException as e:

        raise RuntimeError(
            "No se puede conectar con Ollama. " "Comprueba que esté ejecutándose."
        ) from e


# =====================================
# LIBERAR MODELOS
# =====================================


def get_loaded_models():
    """Devuelve los nombres de los modelos que Ollama tiene en memoria."""

    try:

        response = requests.get(OLLAMA_PS_URL, timeout=5)
        response.raise_for_status()

        data = response.json()

    except (requests.RequestException, ValueError):
        return []

    models = []

    for item in data.get("models", []):

        name = item.get("name") or item.get("model")

        if name:
            models.append(name)

    return models


def _model_key(name):

    return name.split(":")[0].strip().lower()


def unload_model(model):
    """Pide a Ollama que descargue el modelo de memoria (keep_alive = 0)."""

    try:

        requests.post(
            OLLAMA_GENERATE_URL,
            json={
                "model": model,
                "keep_alive": 0,
            },
            timeout=10,
        )

    except requests.RequestException:
        pass


def release_other_models(current):
    """Libera los modelos cargados que no se están usando.

    Solo descarga modelos que ya están en memoria: nunca carga un modelo
    únicamente para descargarlo.
    """

    if not OLLAMA_UNLOAD_OTHERS:
        return []

    loaded = get_loaded_models()

    if not loaded:
        return []

    current_key = _model_key(current)

    professor_keys = {_model_key(language["model"]) for language in LANGUAGES.values()}

    released = []

    for name in loaded:

        key = _model_key(name)

        if key == current_key or key not in professor_keys:
            continue

        unload_model(name)
        released.append(name)

    return released


# =====================================
# PREPARAR MODELO OLLAMA
# =====================================


def warmup_ollama(language):

    released = release_other_models(language["model"])

    if released:
        print("\nLiberando otros modelos de la memoria:", ", ".join(released))

    start = monotonic()

    try:

        with terminal_activity("Preparando el modelo de Ollama..."):
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": language["model"],
                    "messages": [
                        {
                            "role": "user",
                            "content": language["greeting"],
                        }
                    ],
                    "stream": False,
                    "keep_alive": OLLAMA_KEEP_ALIVE,
                    "think": OLLAMA_THINKING,
                },
                timeout=OLLAMA_TIMEOUT,
            )

            response.raise_for_status()

        elapsed = monotonic() - start

        print(f"Modelo cargado correctamente en {elapsed:.1f} s.")

        if elapsed > 20:

            print(
                "Aviso: la carga fue lenta. Si se repite, libera memoria con "
                '«liberar», revisa «ollama ps» o pon OLLAMA_KEEP_ALIVE = "30m" '
                "en config.py."
            )

    except requests.RequestException as e:

        raise RuntimeError(f"No se pudo preparar Ollama: {e}") from e


# =====================================
# IDIOMA DEL TEXTO (SIN MODELO)
# =====================================

LANGUAGE_KEYS = {
    "German": "de",
    "English": "en",
    "Japanese": "ja",
}

# Nombre del idioma del estudiante para el prompt de ayuda
LANGUAGE_NAMES = {
    "es": "Spanish",
    "en": "English",
    "de": "German",
    "ja": "Japanese",
}


def _load_stopwords_by_language():

    data = json.loads(STOPWORDS_FILE.read_text(encoding="utf-8"))

    return {
        code: {str(word).lower() for word in words}
        for code, words in data.get("idiomas", {}).items()
    }


STOPWORDS_BY_LANGUAGE = _load_stopwords_by_language()

# Prompt del paso de comprobación: el modelo responde solo JSON
LANGUAGE_CHECK_SYSTEM = (
    "You identify the language of a learner's message. Reply only with JSON, "
    'for example {"idioma": "es"}. Allowed values: "es", "en", "de", "ja", '
    '"otro". Use "otro" for any other language.'
)

# Variantes que puede devolver el modelo, normalizadas a códigos
LANGUAGE_ALIASES = {
    "es": "es",
    "espanol": "es",
    "español": "es",
    "castellano": "es",
    "spanish": "es",
    "en": "en",
    "ingles": "en",
    "inglés": "en",
    "english": "en",
    "de": "de",
    "aleman": "de",
    "alemán": "de",
    "german": "de",
    "deutsch": "de",
    "ja": "ja",
    "japones": "ja",
    "japonés": "ja",
    "japanese": "ja",
    "日本語": "ja",
    "otro": "otro",
    "other": "otro",
    "unknown": "otro",
}


def detect_language_with_model(text, model):
    """Pide al modelo el idioma del estudiante en JSON estructurado."""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "messages": [
                {
                    # Neutraliza la persona del profesor para esta llamada.
                    "role": "system",
                    "content": LANGUAGE_CHECK_SYSTEM,
                },
                {
                    "role": "user",
                    "content": text,
                },
            ],
            "stream": False,
            "format": "json",
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "think": OLLAMA_THINKING,
            "options": {
                "num_predict": LANGUAGE_CHECK_NUM_PREDICT,
                "temperature": 0,
            },
        },
        timeout=LANGUAGE_CHECK_TIMEOUT,
    )

    response.raise_for_status()

    data = json.loads(response.json()["message"]["content"])

    if not isinstance(data, dict):

        return None

    detected = ""

    for key in ("idioma", "idioma_estudiante", "language"):

        if key in data:

            detected = str(data[key]).strip().lower()

            break

    # Normaliza variantes: "Español", "es-ES", "english"...
    detected = detected.split("-")[0].strip()

    return LANGUAGE_ALIASES.get(detected, detected or None)


def detect_language(text):
    """Adivina el idioma con alfabetos y stopwords (sin llamar al modelo)."""

    # Japonés: los kana (y los kanji) son inconfundibles
    if any("\u3040" <= char <= "\u30ff" or "\u4e00" <= char <= "\u9fff" for char in text):

        return "ja"

    words = re.findall(r"[^\W\d_]+", text.lower())

    scores = {
        code: sum(1 for word in words if word in stopwords)
        for code, stopwords in STOPWORDS_BY_LANGUAGE.items()
    }

    if not scores:

        return None

    best = max(scores, key=scores.get)

    # Sin pistas o empate: no se puede decidir con seguridad
    if scores[best] == 0 or list(scores.values()).count(scores[best]) > 1:

        return None

    return best


def detect_student_language(text, language):
    """Devuelve (idioma según el modelo, idioma según la detección local)."""

    detected = None

    # COMPROBACIÓN CON EL MODELO (respuesta JSON estructurada)
    if LANGUAGE_CHECK_MODEL:

        try:

            detected = detect_language_with_model(text, language["model"])

        except Exception:

            detected = None

    # Red de seguridad: detección local con stopwords y alfabetos
    return detected, detect_language(text)


def check_student_language(text, language):
    """Devuelve (idioma del modelo, idioma local, si necesita traducción)."""

    expected = LANGUAGE_KEYS.get(language.get("code", ""))

    detected, local = detect_student_language(text, language)

    if not expected:

        needs = True

    elif (detected is not None and detected != expected) or (
        local is not None and local != expected
    ):

        # Si el modelo o la detección local ven otro idioma, se traduce
        needs = True

    elif detected is None and local is None:

        # Sin ninguna pista: se traduce (si ya estaba, la traducción vuelve igual)
        needs = True

    else:

        needs = False

    return detected, local, needs


def needs_translation(text, language):
    """True si el texto del estudiante está en otro idioma que el del profesor."""

    return check_student_language(text, language)[2]


# =====================================
# TRADUCCIÓN DE INSTRUCCIONES
# =====================================


def translate_instruction(text, language, model):
    """Traduce la instrucción al idioma del profesor (mismo modelo)."""

    translator_model = TRANSLATOR_MODEL or model

    prompt = get_prompt(
        language["model"],
        "traduccion",
        f"Traduce al {language['name'].lower()} el siguiente mensaje de un "
        "estudiante. Si ya está en ese idioma, devuélvelo sin cambios. No "
        "expliques nada; responde solo con la traducción.",
    )

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": translator_model,
            "messages": [
                {
                    # Neutraliza la persona del profesor para esta llamada.
                    "role": "system",
                    "content": (
                        "You are a precise translator. Reply only with the "
                        "translation, without comments or explanations. Keep "
                        "proper nouns and grammar terms (for example "
                        "'present perfect') in the original language."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt + "\n\n" + text,
                },
            ],
            "stream": False,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "think": OLLAMA_THINKING,
            "options": {"num_predict": TRANSLATOR_NUM_PREDICT},
        },
        timeout=TRANSLATOR_TIMEOUT,
    )

    response.raise_for_status()

    return response.json()["message"]["content"].strip()


def answer_translation_language(student_language, info=None):
    """Idioma al que se traduce la respuesta del profesor.

    Si el estudiante fijó un idioma al iniciar, se usa ese; si no, el detectado
    en el turno (modelo o detección local).
    """

    if student_language:

        return student_language

    info = info or {}

    return info.get("detected") or info.get("local")


def show_answer_translation(answer, language, model, student_language):
    """Muestra la respuesta traducida al idioma del estudiante (solo ayuda).

    No se guarda en el historial, ni en la memoria de la sesión, ni en el grafo:
    únicamente se imprime por pantalla.
    """

    if not SHOW_ANSWER_TRANSLATION or not answer:

        return

    expected = LANGUAGE_KEYS.get(language.get("code", ""))

    target = LANGUAGE_NAMES.get(student_language or "")

    # Nada que traducir si el estudiante ya habla el idioma del profesor
    if not target or student_language == expected:

        return

    prompt = get_prompt(
        language["model"],
        "traduccion_ayuda",
        "Translate the following teacher message into {idioma}. Do not "
        "explain anything; reply only with the translation.",
    ).replace("{idioma}", target)

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": TRANSLATOR_MODEL or model,
                "messages": [
                    {
                        # Neutraliza la persona del profesor para esta llamada.
                        "role": "system",
                        "content": (
                            "You are a precise translator. Reply only with the "
                            "translation, without comments or explanations."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt + "\n\n" + answer,
                    },
                ],
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "think": OLLAMA_THINKING,
                "options": {"num_predict": ANSWER_TRANSLATION_NUM_PREDICT},
            },
            timeout=TRANSLATOR_TIMEOUT,
        )

        response.raise_for_status()

        translated = response.json()["message"]["content"].strip()

    except Exception:

        return

    if translated:

        print("📝 Traducción (ayuda):", translated)


# =====================================
# HISTORIAL: PRESUPUESTO DE CONTEXTO
# =====================================


def trim_history(messages, budget):
    """Conserva los turnos más recientes que caben en el presupuesto."""

    if budget <= 0:
        return []

    kept = []
    total = 0

    for message in reversed(messages):

        length = len(message.get("content", ""))

        if kept and total + length > budget:
            break

        kept.append(message)
        total += length

    kept.reverse()

    while kept and kept[0].get("role") == "assistant":
        kept.pop(0)

    return kept


def _total_chars(messages):

    return sum(len(message.get("content", "")) for message in messages)


def summarize_history(model, previous_summary, old_messages):

    transcript = "\n".join(
        f"{message['role']}: {message.get('content', '')[:600]}" for message in old_messages
    )

    prompt = get_prompt(
        model,
        "resumen",
        "Resume en español, en tercera persona y en máximo 150 palabras, lo "
        "esencial de esta conversación de una clase de idiomas: temas tratados, "
        "errores del estudiante, vocabulario aprendido y objetivos pendientes. "
        "Conserva la información útil para continuar la clase.",
    )

    if previous_summary:
        prompt += "\n\n" + previous_summary + "\n\n"

    prompt += "\n\nConversación:\n" + transcript

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "stream": False,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "think": OLLAMA_THINKING,
            "options": {"num_predict": SUMMARY_NUM_PREDICT},
        },
        timeout=OLLAMA_TIMEOUT,
    )

    response.raise_for_status()

    summary = response.json()["message"]["content"].strip()

    return summary[:SUMMARY_MAX_CHARS]


def compress_history(memory, messages, model):
    """Resume los turnos antiguos para conservar la memoria de la sesión.

    Mantiene como máximo MAX_HISTORY_DIALOGS diálogos; al superar el límite,
    los turnos más antiguos se resumen y se conservan en memory["summary"].
    """

    if len(messages) <= MAX_HISTORY_DIALOGS * 2 and _total_chars(messages) <= MAX_HISTORY_CHARS:

        return False

    keep = 20
    cut = len(messages) - keep

    if cut <= 0:
        return False

    old_messages = messages[:cut]

    try:

        with terminal_activity("Resumiendo la conversación para recordarla..."):
            summary = summarize_history(
                model,
                memory.get("summary", ""),
                old_messages,
            )

    except Exception:

        return False

    if not summary:
        return False

    del messages[:cut]
    memory["summary"] = summary

    return True


def reset_conversation(messages, memory=None):
    """Borra el historial de la sesión y el resumen de memoria.

    Devuelve cuántos mensajes se han eliminado.
    """

    cleared = len(messages)

    messages.clear()

    if memory is not None:

        memory["summary"] = ""

    return cleared


def restart_conversation(messages, memory=None):
    """Reinicia la conversación y avisa de lo borrado."""

    cleared = reset_conversation(messages, memory)

    if cleared:

        print(f"\n🧹 Conversación reiniciada: {cleared} mensajes y la " "memoria borrados.")

    else:

        print("\n🧹 La conversación ya estaba vacía.")

    print("Puedes empezar de nuevo cuando quieras.")

    return cleared


def ask_teacher(text, messages, model, summary="", language=None, info=None):

    # TRADUCIR SOLO SI EL ESTUDIANTE USA OTRO IDIOMA
    if TRANSLATE_INSTRUCTIONS and language:

        expected = LANGUAGE_KEYS.get(language.get("code", ""))

        detected, local, needs = check_student_language(text, language)

        if info is not None:

            info["detected"] = detected
            info["local"] = local
            info["needs"] = needs
            info["expected"] = expected

        print(
            f"\n🌐 Idioma del estudiante: {detected or local or 'desconocido'}"
            f" · profesor: {expected or '?'}",
        )

        if needs:

            try:

                translated = translate_instruction(text, language, model)

            except Exception:

                translated = None

            if translated and translated.strip() and translated.strip() != text.strip():

                print(f"🌐 Traducido al {language['name']}:", translated.strip())
                text = translated.strip()

    messages.append(
        {
            "role": "user",
            "content": text,
        }
    )

    # CONSULTAR LA BIBLIOTECA
    # El contexto se envía a Ollama pero no se guarda en el historial
    try:
        context = build_context(text, model)
    except Exception as e:
        context = None
        print(f"\nAviso: biblioteca no disponible ({e})")

    parts = []

    if summary:
        label = get_prompt(
            model,
            "memoria",
            "MEMORIA DE LA SESIÓN (resumen de turnos anteriores): ",
        )
        parts.append(label + summary)

    if context:
        parts.append(context)

    if parts:
        content = "\n\n".join(parts) + "\n\n---\n\nMensaje del estudiante: " + text
    else:
        content = messages[-1]["content"]

    # Recortar el historial para no desbordar num_ctx (mantiene los turnos recientes)
    budget = MAX_HISTORY_CHARS - len(content)

    payload_messages = trim_history(messages[:-1], budget) + [
        {
            "role": "user",
            "content": content,
        }
    ]

    request_payload = {
        "model": model,
        "messages": payload_messages,
        "stream": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "think": OLLAMA_THINKING,
    }

    if OLLAMA_NUM_PREDICT:
        request_payload["options"] = {"num_predict": OLLAMA_NUM_PREDICT}

    try:

        with terminal_activity("El profesor está preparando su respuesta..."):
            response = requests.post(
                OLLAMA_URL,
                json=request_payload,
                timeout=OLLAMA_TIMEOUT,
            )

            response.raise_for_status()

        answer = response.json()["message"]["content"]

        if not answer.strip():
            raise ValueError("Ollama devolvió una respuesta vacía.")

        messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

        return answer

    except requests.exceptions.ReadTimeout as e:

        messages.pop()

        raise RuntimeError(
            "Ollama tardó más de "
            f"{OLLAMA_TIMEOUT} segundos en responder.\n"
            "Prueba a repetir la frase, a acortarla, a subir OLLAMA_TIMEOUT "
            "en config.py o a fijar OLLAMA_NUM_PREDICT (por ejemplo 400) para "
            "limitar la longitud de las respuestas."
        ) from e

    except Exception:

        messages.pop()
        raise


# =====================================
# GRABACIÓN DE AUDIO
# =====================================


def record_audio(input_device, language):

    chunks = []
    audio_status = []

    info = sd.query_devices(input_device)

    samplerate = int(info["default_samplerate"])

    def callback(indata, frames, time, status):

        if status:
            audio_status.append(str(status))

        chunks.append(indata.copy())

    print(f"\nHabla en {language['name']} y pulsa ENTER para terminar.")

    with sd.InputStream(
        device=input_device,
        channels=1,
        samplerate=samplerate,
        dtype="int16",
        callback=callback,
    ):
        with terminal_activity("Grabando...", recording=True):
            input()

    for status in audio_status:
        print("Audio:", status)

    if not chunks:
        print("No se ha grabado audio.")
        return None

    audio = np.concatenate(chunks, axis=0)

    filename = AUDIO_DIR / "conversacion.wav"

    sf.write(
        filename,
        audio,
        samplerate,
        subtype="PCM_16",
    )

    return filename


# =====================================
# RECONOCIMIENTO DE VOZ: WHISPER
# =====================================


def transcribe(filename, whisper_model_path, language):

    # Por defecto Whisper detecta el idioma (el estudiante puede hablar en español)
    whisper_language = None

    if WHISPER_LANGUAGE == "profesor":

        whisper_language = language["whisper"]

    with terminal_activity("Transcribiendo tu audio con Whisper..."):
        result = mlx_whisper.transcribe(
            str(filename),
            path_or_hf_repo=str(whisper_model_path),
            language=whisper_language,
            task="transcribe",
            verbose=None,
        )

    return result["text"].strip()


# =====================================
# SÍNTESIS DE VOZ: PIPER
# =====================================


def speak(text, voice, output_device, slow=False):

    filename = AUDIO_DIR / "respuesta.wav"

    command = [
        sys.executable,
        "-m",
        "piper",
        "--model",
        str(voice),
        "--output_file",
        str(filename),
    ]

    if slow:

        command += ["--length-scale", str(PRONUNCIATION_SLOW_SCALE)]

    command.append(text)

    with terminal_activity("Generando la voz con Piper..."):
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    audio, samplerate = sf.read(
        filename,
        dtype="float32",
    )

    with terminal_activity("Reproduciendo la respuesta..."):
        sd.play(
            audio,
            samplerate,
            device=output_device,
        )

        sd.wait()


# =====================================
# MOSTRAR CONFIGURACIÓN
# =====================================


def show_configuration(
    language,
    whisper_model_path,
    devices,
    input_device,
    output_device,
    student_language=None,
):

    print("\n" + "=" * 45)
    print("🌍 PROFESOR PERSONAL DE IDIOMAS")
    print("=" * 45)

    print("\nIdioma:", language["name"])
    print("Modelo IA:", language["model"])
    print(
        "Whisper:",
        language["whisper"] if WHISPER_LANGUAGE == "profesor" else "detección automática",
    )
    print("Voz Piper:", language["voice"])
    print("Modelo Whisper:", whisper_model_path.name)
    print("Timeout Ollama:", f"{OLLAMA_TIMEOUT} s")
    print("Liberación por inactividad:", OLLAMA_KEEP_ALIVE)
    print("Razonamiento del modelo:", "activado" if OLLAMA_THINKING else "desactivado")
    print("Memoria de la sesión:", f"{MAX_HISTORY_DIALOGS} diálogos")

    if TRANSLATE_INSTRUCTIONS:
        print(
            "Traducción de instrucciones:",
            (TRANSLATOR_MODEL or "mismo modelo del profesor") + " (solo si el idioma cambia)",
        )
        print(
            "Comprobación del idioma:",
            "modelo en JSON" if LANGUAGE_CHECK_MODEL else "detección local",
        )
        if not SHOW_ANSWER_TRANSLATION:

            print("Traducción de la respuesta:", "desactivada")

        elif student_language:

            print(
                "Traducción de la respuesta:",
                "al " + TRANSLATION_NAMES.get(student_language, student_language) + " (fijado)",
            )

        else:

            print("Traducción de la respuesta:", "visible (no se guarda)")
    else:
        print("Traducción de instrucciones: desactivada")

    if OLLAMA_NUM_PREDICT:
        print("Máx. tokens respuesta:", OLLAMA_NUM_PREDICT)

    print("\nMicrófono:", devices[input_device]["name"])
    print("Salida de audio:", devices[output_device]["name"])


# =====================================
# BIBLIOTECA DE CONOCIMIENTO
# =====================================


def manage_library(command):

    parts = command.split(maxsplit=2)
    action = parts[1].lower() if len(parts) > 1 else "listar"

    try:

        if action == "listar":

            documents = list_pdfs()

            if not documents:
                print("\nLa biblioteca está vacía.")
                print(f"Carpeta de la biblioteca: {KNOWLEDGE_DIR}")
                print("Añade PDFs con: biblioteca agregar /ruta/archivo.pdf")
                return

            print(f"\n📚 Biblioteca ({len(documents)} documentos):")

            for number, doc in enumerate(documents, start=1):
                size_kb = doc["size"] / 1024
                modified = doc["modified"].strftime("%d/%m/%Y %H:%M")
                print(f"{number}. {doc['name']} · {size_kb:.0f} KB · {modified}")

        elif action in ("estado", "status"):

            print(
                "\nConocimiento:",
                "activado" if is_enabled() else "desactivado",
            )
            print("Documentos en la biblioteca:", len(list_pdfs()))

        elif action in ("activar", "encender", "on"):

            enable()

            if not list_pdfs():
                print("\n✅ Conocimiento activado.")
                print("Añade PDFs con: biblioteca agregar /ruta/archivo.pdf")
                return

            try:

                with terminal_activity("Cargando el grafo de conocimiento..."):
                    stats = load_graph()

                print(
                    f"\n✅ Conocimiento activado: {stats['chunks']} fragmentos · "
                    f"{stats['concepts']} conceptos"
                )
                print("El profesor usará la biblioteca a partir de ahora.")

            except Exception as e:

                print("\nConocimiento activado, pero no se pudo cargar el grafo:", e)

        elif action in ("desactivar", "apagar", "off"):

            disable()

            print("\n⏸️ Conocimiento desactivado.")
            print("El profesor responderá sin usar el grafo.")

        elif action == "agregar":

            if len(parts) < 3:
                print("\nUso: biblioteca agregar /ruta/al/archivo.pdf")
                return

            saved = add_pdf(parts[2].strip())

            print("\nDocumento añadido:", saved.name)
            print("El profesor podrá usarlo a partir de ahora.")

        elif action == "quitar":

            if len(parts) < 3:
                print("\nUso: biblioteca quitar <número o nombre>")
                return

            target = resolve_pdf(parts[2].strip())

            answer = input(f"\n¿Quitar '{target.name}' de la biblioteca? (s/n): ").strip().lower()

            if answer in ("s", "si", "sí"):
                delete_pdf(target)
                print("Documento eliminado.")
            else:
                print("Operación cancelada.")

        elif action == "buscar":

            query = parts[2].strip() if len(parts) > 2 else ""

            if not query:
                print("\nUso: biblioteca buscar <texto a buscar>")
                return

            with terminal_activity("Buscando en la biblioteca..."):
                results = search(query)

            if not results:
                print("\nSin resultados en la biblioteca.")
                return

            for item in results:
                print(
                    f"\n[{item['document']} — página {item['page']}]"
                    f" (relevancia {item['score']:.2f})"
                )
                preview = item["text"][:400]
                print(preview + ("…" if len(item["text"]) > 400 else ""))

        elif action == "grafo":

            if len(parts) > 2 and parts[2].strip().lower() in (
                "borrar",
                "limpiar",
                "reset",
            ):

                deleted = clear_graph()

                if deleted:
                    print("\n🧠 Grafo borrado. Se reconstruirá en la próxima consulta.")
                else:
                    print("\nNo había ningún grafo guardado.")

                return

            summary = graph_summary()

            if not summary["chunks"]:
                print("\nLa biblioteca está vacía.")
                print(f"Carpeta de la biblioteca: {KNOWLEDGE_DIR}")
                return

            print(
                f"\n🧠 Grafo de conocimiento: {summary['concepts']} conceptos · "
                f"{summary['chunks']} fragmentos · {summary['edges']} conexiones"
            )

            print("\nConceptos principales:")

            for concept, frequency in summary["top_concepts"]:
                print(f"  · {concept} ({frequency})")

            exported = export_graph()
            print("\nGrafo exportado en:", exported)

        else:
            print("\nAcción no válida:", action)
            print(
                "Acciones: listar · agregar · quitar · buscar · grafo · "
                "estado · activar · desactivar"
            )

    except Exception as e:
        print("\nError en la biblioteca:", e)


# =====================================
# COMANDOS DIRECTOS
# =====================================

LIBRARY_ALIASES = {
    "listar": "listar",
    "documentos": "listar",
    "agregar": "agregar",
    "añadir": "agregar",
    "anadir": "agregar",
    "quitar": "quitar",
    "eliminar": "quitar",
    "buscar": "buscar",
    "grafo": "grafo",
    "estado": "estado",
    "activar": "activar",
    "encender": "activar",
    "desactivar": "desactivar",
    "apagar": "desactivar",
}


# =====================================
# PRONUNCIACIÓN DE LOS DIÁLOGOS
# =====================================


def last_teacher_message(messages):

    for message in reversed(messages):

        if message.get("role") == "assistant":

            return (message.get("content") or "").strip()

    return ""


def format_message(index, role, text):

    icon = "🗣️" if role == "user" else "👨‍🏫"
    who = "Tú" if role == "user" else "Profesor"

    return f"[{index}] {icon} {who}: {text}"


def show_dialogue(messages, limit=20):

    if not messages:

        print("\nTodavía no hay diálogos en esta sesión.")
        return

    start = max(0, len(messages) - limit)

    print("\nDIÁLOGOS DE LA SESIÓN (escribe el número, «escuchar <n>» o «lento <n>»):")

    for index in range(start, len(messages)):

        message = messages[index]
        who = "Tú" if message.get("role") == "user" else "Profesor"
        text = " ".join((message.get("content") or "").split())

        print(f"  [{index + 1}] {who}: {text[:120]}")

    if start > 0:

        print(f"  (se muestran los últimos {limit} de {len(messages)})")


def play_dialogue(index, messages, voice, output_device, slow=False):

    if not 1 <= index <= len(messages):

        print(f"\nNo existe el diálogo {index}. Usa «dialogos» para ver la lista.")
        return True

    message = messages[index - 1]
    text = (message.get("content") or "").strip()

    if not text:

        print("\nEse diálogo está vacío.")
        return True

    if voice is None or output_device is None:

        print("\nLa voz no está disponible.")
        return True

    who = "Tú" if message.get("role") == "user" else "Profesor"

    print(f"\n🔊 [{index}] {who}:", text)
    speak(text, voice, output_device, slow=slow)

    return True


def speak_text(text, voice, output_device, slow=False):

    text = (text or "").strip()

    if not text:

        return True

    if voice is None or output_device is None:

        print("\nLa voz no está disponible.")
        return True

    print("\n🔊 Pronunciación:", text)
    speak(text, voice, output_device, slow=slow)

    return True


def handle_pronunciation(command, messages, voice, output_device):
    """Atiende los comandos de pronunciación. Devuelve True si era uno de ellos."""

    normalized = command.strip().lower()

    if not normalized:

        return False

    slow = False
    slow_prefix = False

    # «lento 2» o «lento present perfect»
    if normalized.startswith("lento "):

        slow = True
        slow_prefix = True
        normalized = normalized[len("lento") :].strip()

    first, _, rest = normalized.partition(" ")
    rest = rest.strip()

    if rest == "lento" or rest.startswith("lento "):

        slow = True
        rest = rest[len("lento") :].strip()

    # Atajo numérico: «2» o «lento 2» reproducen ese diálogo
    if first.isdigit() and not rest:

        return play_dialogue(int(first), messages, voice, output_device, slow=slow)

    if first in ("dialogos", "diálogos", "dialogo", "diálogo") and not rest:

        show_dialogue(messages)
        return True

    if first in ("repetir", "repite") and not rest:

        text = last_teacher_message(messages)

        if not text:

            print("\nTodavía no hay una respuesta del profesor que repetir.")
            return True

        if voice is None or output_device is None:

            print("\nLa voz no está disponible.")
            return True

        print("\n🔊 Profesor:", text)
        speak(text, voice, output_device, slow=slow)
        return True

    if first == "pronunciar":

        if not rest:

            print("\nUso: pronunciar [lento] <texto>")
            return True

        return speak_text(rest, voice, output_device, slow=slow)

    if first == "escuchar":

        if not rest.isdigit():

            return False

        return play_dialogue(int(rest), messages, voice, output_device, slow=slow)

    # «lento <texto>» sin comando: se pronuncia el texto
    if slow_prefix:

        return speak_text(normalized, voice, output_device, slow=True)

    return False


# =====================================
# COMANDOS DISPONIBLES Y AUTOCOMPLETADO
# =====================================

COMMANDS = [
    ("ayuda", "mostrar esta lista"),
    ("modo profesor", "corrección detallada"),
    ("modo conversación", "conversación natural"),
    ("biblioteca", "gestionar la biblioteca de conocimiento"),
    ("liberar", "descargar los modelos de Ollama de la memoria"),
    ("repetir [lento]", "oír otra vez la última respuesta del profesor"),
    ("dialogos", "ver los diálogos de la sesión numerados"),
    ("escuchar [lento] <n>", "oír el diálogo número n"),
    ("<n>", "atajo de «escuchar <n>» (por ejemplo «2» o «lento 2»)"),
    ("pronunciar [lento] <texto>", "oír cómo se pronuncia un texto"),
    ("reiniciar", "nueva conversación: borra el historial y la memoria"),
    ("salir", "terminar"),
]


def command_completions():

    completions = set(LIBRARY_ALIASES)

    for command, _ in COMMANDS:

        clean = re.sub(r"\s*\[[^\]]+\]", "", command)
        clean = re.sub(r"\s*<[^>]+>", "", clean).strip()

        if clean and not clean.startswith("<"):

            completions.add(clean + " ")

    for subcommand in ("listar", "agregar", "quitar", "buscar", "grafo"):

        completions.add("biblioteca " + subcommand + " ")

    for state in ("estado", "activar", "desactivar"):

        completions.add("biblioteca " + state)

    completions.update(
        {
            "lento ",
            "escuchar lento ",
            "repetir lento",
            "pronunciar lento ",
        }
    )

    return sorted(completions)


COMPLETIONS = command_completions()


def setup_completion():

    try:

        import readline

    except ImportError:

        return False

    def completer(text, state):

        buffer = readline.get_line_buffer().lower()

        matches = [
            candidate
            for candidate in COMPLETIONS
            if candidate.startswith(buffer) and candidate != buffer
        ]

        return matches[state] if state < len(matches) else None

    try:

        readline.set_completer(completer)
        readline.set_completer_delims("")

        if "libedit" in (getattr(readline, "__doc__", "") or ""):

            readline.parse_and_bind("bind ^I rl_complete")

        else:

            readline.parse_and_bind("tab: complete")

    except Exception:

        return False

    return True


def suggest_command(text):
    """Sugiere un comando parecido si el texto parece escrito a medias."""

    normalized = text.strip().lower()

    if not normalized or len(normalized.split()) > 2:

        return None

    candidates = [command for command, _ in COMMANDS if not command.startswith("<")] + sorted(
        LIBRARY_ALIASES
    )

    # Un comando exacto no necesita sugerencia (ya se habría ejecutado)
    if normalized in candidates:

        return None

    matches = difflib.get_close_matches(normalized, candidates, n=1, cutoff=0.8)

    if matches:

        return matches[0]

    if len(normalized) >= 3:

        for candidate in candidates:

            if candidate.startswith(normalized):

                return candidate

    return None


def show_commands():

    print("\nCOMANDOS (se ejecutan al instante, sin pasar por el profesor):")
    print("ENTER = hablar · También puedes escribir tu frase y pulsar ENTER")

    for command, description in COMMANDS:

        print(f"{command} = {description}")

    print("   listar · agregar <ruta> · quitar <n> · buscar <texto> · grafo [borrar]")
    print("   estado · activar · desactivar = usar o no el grafo al responder")
    print("TAB = completar comandos · escribe el número de un diálogo para oírlo")


def handle_command(command):

    normalized = command.strip().lower()

    if not normalized:
        return False

    if normalized in ("salir", "exit", "quit"):
        return "salir"

    if normalized in (
        "reiniciar",
        "reiniciar la conversación",
        "reiniciar la conversacion",
        "reiniciar conversación",
        "reiniciar conversacion",
        "reset",
        "clear",
        "limpiar",
        "limpiar historial",
        "limpiar la conversación",
        "limpiar la conversacion",
        "limpiar conversación",
        "limpiar conversacion",
        "borrar historial",
        "borrar la conversación",
        "borrar la conversacion",
        "borrar conversación",
        "borrar conversacion",
        "nueva conversación",
        "nueva conversacion",
        "nueva sesión",
        "nueva sesion",
        "empezar de nuevo",
        "borrar memoria",
    ):
        return "reiniciar"

    if normalized in ("ayuda", "help", "comandos", "?"):
        show_commands()
        return True

    if normalized in ("modo profesor", "modo conversación", "modo conversacion"):
        return "modo"

    first, _, _ = normalized.partition(" ")
    _, _, original_rest = command.strip().partition(" ")

    if normalized in (
        "liberar",
        "liberar modelo",
        "liberar modelos",
        "descargar modelo",
        "descargar modelos",
    ):

        released = []

        for name in get_loaded_models():

            unload_model(name)
            released.append(name)

        if released:
            print("\n🧹 Modelos liberados de la memoria:", ", ".join(released))
        else:
            print("\nNo había ningún modelo cargado.")

        print("La próxima respuesta volverá a cargar el modelo que uses.")

        return True

    if first == "biblioteca":

        manage_library(command.strip())

        return True

    if first in LIBRARY_ALIASES:

        library_command = "biblioteca " + LIBRARY_ALIASES[first]

        if original_rest.strip():
            library_command += " " + original_rest.strip()

        manage_library(library_command)

        return True

    return False


# =====================================
# CONVERSACIÓN
# =====================================


def main():

    # Seleccionar idioma
    language = select_language()

    if language is None:
        return

    # Obtener configuración del idioma
    model = language["model"]
    voice = language["voice_path"]

    # Idioma al que se traducen las respuestas del profesor (None = automático)
    student_language = select_translation_language()

    # Comprobar voz
    check_voice(language)

    # Localizar Whisper
    whisper_model_path = find_whisper_model()

    # Detectar dispositivos
    devices, input_device, output_device = get_audio_devices()

    # Mostrar configuración
    show_configuration(
        language,
        whisper_model_path,
        devices,
        input_device,
        output_device,
        student_language,
    )

    # Comprobar Ollama
    check_ollama(model)

    # Preparar modelo
    warmup_ollama(language)

    # Cargar el grafo de conocimiento (solo si está activado y hay PDFs)
    if list_pdfs() and is_enabled():

        try:

            with terminal_activity("Cargando el grafo de conocimiento..."):
                stats = load_graph()

            print(
                f"Grafo de conocimiento: {stats['chunks']} fragmentos · "
                f"{stats['concepts']} conceptos"
            )

        except Exception as e:

            print("Aviso: no se pudo cargar el grafo de conocimiento:", e)

    elif list_pdfs():

        print("\nConocimiento desactivado: el profesor responderá sin la biblioteca.")
        print("Actívalo con: biblioteca activar")

    # Historial independiente de la sesión
    messages = []

    # Memoria de la sesión: resumen de los turnos antiguos
    memory = {"summary": ""}

    show_commands()

    # Autocompletado de comandos con TAB
    setup_completion()

    while True:

        command = input("\nEscribe tu frase o pulsa ENTER para hablar: ").strip()

        # COMANDOS DIRECTOS (no pasan por el profesor)
        action = handle_command(command)

        if action == "salir":

            print("\n¡Hasta pronto!")
            break

        if action == "reiniciar":

            restart_conversation(messages, memory)

            continue

            continue

        if action == "modo":

            messages.append(
                {
                    "role": "user",
                    "content": "A partir de ahora utiliza " + command,
                }
            )

            print("\n✅ Modo actualizado:", command)

            continue

        if action:
            continue

        # COMANDOS DE PRONUNCIACIÓN (repetir, dialogos, escuchar, pronunciar)
        if handle_pronunciation(command, messages, voice, output_device):
            continue

        # SUGERENCIAS: ¿te referías a un comando?
        suggestion = suggest_command(command)

        if suggestion:

            print(f"\n🤔 No he entendido «{command}». ¿Querías decir «{suggestion}»?")
            print("Escribe «ayuda» para ver todos los comandos o pulsa ENTER para hablar.")
            continue

        # ENTRADA DE TEXTO O AUDIO
        if command:

            text = command

            print("\n" + format_message(len(messages) + 1, "user", text))

        else:

            try:

                filename = record_audio(
                    input_device,
                    language,
                )

                if filename is None:
                    continue

                text = transcribe(
                    filename,
                    whisper_model_path,
                    language,
                )

                print("\n" + format_message(len(messages) + 1, "user", text))

                if not text:

                    print("No se ha reconocido ninguna frase.")

                    continue

            except Exception as e:

                print(
                    "\nError de grabación o transcripción:",
                    e,
                )

                continue

        # RESPUESTA DEL PROFESOR
        try:

            turn = {}

            answer = ask_teacher(
                text,
                messages,
                model,
                memory["summary"],
                language,
                turn,
            )

            print("\n" + format_message(len(messages), "assistant", answer))

            # Ayuda: traducción de la respuesta (solo se muestra, no se guarda)
            show_answer_translation(
                answer,
                language,
                model,
                answer_translation_language(student_language, turn),
            )

            speak(
                answer,
                voice,
                output_device,
            )

            # Conservar la memoria de la sesión (resume turnos antiguos si hace falta)
            compress_history(memory, messages, model)

        except Exception as e:

            print("\nError:", e)

    print("\nConversación terminada.")


# =====================================
# INICIO DEL PROGRAMA
# =====================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\n\nPrograma interrumpido.")

    except Exception as e:

        print(f"\nError al iniciar el asistente: {e}")
