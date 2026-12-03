import logging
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
    LANGUAGES,
    get_language_config,
    WHISPER_MODEL_DIR,
    OLLAMA_URL,
    OLLAMA_TAGS_URL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_TIMEOUT,
    INPUT_DEVICE_NAME,
    OUTPUT_DEVICE_NAME,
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
# PREPARAR MODELO OLLAMA
# =====================================


def warmup_ollama(language):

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
                },
                timeout=OLLAMA_TIMEOUT,
            )

            response.raise_for_status()

        print("Modelo cargado correctamente.")

    except requests.RequestException as e:

        raise RuntimeError(f"No se pudo preparar Ollama: {e}") from e


# =====================================
# CONEXIÓN CON OLLAMA
# =====================================


def ask_teacher(text, messages, model):

    messages.append(
        {
            "role": "user",
            "content": text,
        }
    )

    try:

        with terminal_activity("El profesor está preparando su respuesta..."):
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "keep_alive": OLLAMA_KEEP_ALIVE,
                },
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

    with terminal_activity("Transcribiendo tu audio con Whisper..."):
        result = mlx_whisper.transcribe(
            str(filename),
            path_or_hf_repo=str(whisper_model_path),
            language=language["whisper"],
            task="transcribe",
            verbose=None,
        )

    return result["text"].strip()


# =====================================
# SÍNTESIS DE VOZ: PIPER
# =====================================


def speak(text, voice, output_device):

    filename = AUDIO_DIR / "respuesta.wav"

    with terminal_activity("Generando la voz con Piper..."):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "piper",
                "--model",
                str(voice),
                "--output_file",
                str(filename),
                text,
            ],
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
):

    print("\n" + "=" * 45)
    print("🌍 PROFESOR PERSONAL DE IDIOMAS")
    print("=" * 45)

    print("\nIdioma:", language["name"])
    print("Modelo IA:", language["model"])
    print("Whisper:", language["whisper"])
    print("Voz Piper:", language["voice"])
    print("Modelo Whisper:", whisper_model_path.name)

    print("\nMicrófono:", devices[input_device]["name"])
    print("Salida de audio:", devices[output_device]["name"])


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
    )

    # Comprobar Ollama
    check_ollama(model)

    # Preparar modelo
    warmup_ollama(language)

    # Historial independiente de la sesión
    messages = []

    print("\nCOMANDOS:")
    print("ENTER = hablar · También puedes escribir tu frase y pulsar ENTER")
    print("modo profesor = corrección detallada")
    print("modo conversación = conversación natural")
    print("reiniciar = nueva conversación")
    print("salir = terminar")

    while True:

        command = input("\nEscribe tu frase o pulsa ENTER para hablar: ").strip()

        # SALIR
        if command.lower() == "salir":

            print("\n¡Hasta pronto!")
            break

        # REINICIAR
        if command.lower() == "reiniciar":

            messages.clear()

            print("Conversación reiniciada.")

            continue

        # CAMBIAR MODO
        if command.lower() in (
            "modo profesor",
            "modo conversación",
        ):

            try:

                answer = ask_teacher(
                    "A partir de ahora utiliza " + command,
                    messages,
                    model,
                )

                print("\n👨‍🏫 Profesor:", answer)

                speak(
                    answer,
                    voice,
                    output_device,
                )

            except Exception as e:

                print("\nError:", e)

            continue

        # ENTRADA DE TEXTO O AUDIO
        if command:

            text = command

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

                print("\n🗣️ Tú:", text)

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

            answer = ask_teacher(
                text,
                messages,
                model,
            )

            print("\n👨‍🏫 Profesor:", answer)

            speak(
                answer,
                voice,
                output_device,
            )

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
