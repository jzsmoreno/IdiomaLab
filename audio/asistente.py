import logging
import subprocess
import sys
from pathlib import Path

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


def get_audio_devices():

    devices = sd.query_devices()

    input_device = next(
        (
            i
            for i, device in enumerate(devices)
            if INPUT_DEVICE_NAME.lower() in device["name"].lower()
            and device["max_input_channels"] > 0
        ),
        None,
    )

    output_device = next(
        (
            i
            for i, device in enumerate(devices)
            if OUTPUT_DEVICE_NAME.lower() in device["name"].lower()
            and device["max_output_channels"] > 0
        ),
        None,
    )

    if input_device is None:
        raise RuntimeError(f"No encuentro el micrófono: {INPUT_DEVICE_NAME}")

    if output_device is None:
        raise RuntimeError(f"No encuentro los auriculares: {OUTPUT_DEVICE_NAME}")

    return devices, input_device, output_device


# =====================================
# COMPROBAR OLLAMA
# =====================================


def check_ollama(model):

    print("\n🔌 Comprobando conexión con Ollama...")

    try:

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

    print("\n🧠 Preparando modelo de inteligencia artificial...")

    try:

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

    info = sd.query_devices(input_device)

    samplerate = int(info["default_samplerate"])

    def callback(indata, frames, time, status):

        if status:
            print("Audio:", status)

        chunks.append(indata.copy())

    print(f"\n🎙️ Grabando... habla en {language['name']}.")

    print("Pulsa ENTER cuando hayas terminado.")

    with sd.InputStream(
        device=input_device,
        channels=1,
        samplerate=samplerate,
        dtype="int16",
        callback=callback,
    ):
        input()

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

    print("\n🧠 Comprendiendo tu voz...")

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

    print("\n🔊 Reproduciendo respuesta...")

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
    print("Auriculares:", devices[output_device]["name"])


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
    print("ENTER = hablar")
    print("modo profesor = corrección detallada")
    print("modo conversación = conversación natural")
    print("reiniciar = nueva conversación")
    print("salir = terminar")

    while True:

        command = input("\nPulsa ENTER para hablar: ").strip()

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
