
#!/bin/bash

set -Eeuo pipefail

# =====================================
# IDIOMALAB - INSTALADOR
# =====================================

BASE="$(cd "$(dirname "$0")" && pwd)"

AUDIO_DIR="$BASE/audio"
MODELS_DIR="$BASE/models"
VOICE_DIR="$BASE/voices"

VENV="$AUDIO_DIR/.venv312"
PYTHON="$VENV/bin/python"

OLLAMA_URL="http://localhost:11434/api/tags"

# =====================================
# FUNCIONES
# =====================================

info() {
    echo ""
    echo "▶ $1"
}

success() {
    echo "✓ $1"
}

error() {
    echo ""
    echo "ERROR: $1" >&2
    exit 1
}

# =====================================
# COMPROBAR ESTRUCTURA
# =====================================

info "Comprobando estructura de IdiomaLab..."

[[ -d "$AUDIO_DIR" ]] || error "No existe audio/"
[[ -d "$MODELS_DIR" ]] || error "No existe models/"
[[ -d "$VOICE_DIR" ]] || error "No existe voices/"

[[ -f "$BASE/config.py" ]] || error "No existe config.py"
[[ -f "$AUDIO_DIR/asistente.py" ]] || error "No existe audio/asistente.py"

[[ -f "$MODELS_DIR/Modelfile.aleman" ]] || error "Falta Modelfile.aleman"
[[ -f "$MODELS_DIR/Modelfile.ingles" ]] || error "Falta Modelfile.ingles"
[[ -f "$MODELS_DIR/Modelfile.japones" ]] || error "Falta Modelfile.japones"

success "Estructura del proyecto correcta."

# =====================================
# COMPROBAR MACOS
# =====================================

info "Comprobando sistema operativo..."

[[ "$(uname -s)" == "Darwin" ]] || error "Se requiere macOS."

[[ "$(uname -m)" == "arm64" ]] || error "Se requiere Apple Silicon."

success "Apple Silicon detectado."

# =====================================
# HOMEBREW
# =====================================

info "Comprobando Homebrew..."

command -v brew >/dev/null 2>&1 || error "Instala Homebrew: https://brew.sh"

# =====================================
# INSTALAR HERRAMIENTAS
# =====================================

info "Instalando herramientas necesarias..."

brew install uv ffmpeg portaudio

if ! command -v ollama >/dev/null 2>&1; then
    brew install ollama
fi

success "Herramientas instaladas."

# =====================================
# PYTHON 3.12
# =====================================

info "Instalando Python 3.12..."

uv python install 3.12

# =====================================
# ENTORNO VIRTUAL
# =====================================

info "Preparando entorno virtual..."

if [[ ! -x "$PYTHON" ]]; then
    uv venv --python 3.12 "$VENV"
else
    success "Entorno virtual existente."
fi

# =====================================
# DEPENDENCIAS PYTHON
# =====================================

info "Instalando dependencias de Python..."

uv pip install --python "$PYTHON" \
    mlx \
    mlx-whisper \
    numpy \
    requests \
    sounddevice \
    soundfile \
    pypdf \
    "piper-tts[ja]"

success "Dependencias instaladas."

# =====================================
# DESCARGAR WHISPER
# =====================================

info "Descargando o verificando Whisper..."

"$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="mlx-community/whisper-large-v3-turbo",
    repo_type="model",
)

print("Whisper disponible en:", path)
PY

success "Whisper preparado."

# =====================================
# DESCARGAR VOCES PIPER
# =====================================

info "Descargando voces de Piper..."

download_voice() {
    local voice="$1"

    if [[ -f "$VOICE_DIR/$voice.onnx" && \
          -f "$VOICE_DIR/$voice.onnx.json" ]]; then

        success "Voz existente: $voice"

    else

        info "Descargando voz: $voice"

        "$PYTHON" -m piper.download_voices \
            --data-dir "$VOICE_DIR" \
            "$voice"

        [[ -f "$VOICE_DIR/$voice.onnx" ]] \
            || error "No se pudo descargar $voice"

        success "Voz descargada: $voice"
    fi
}

download_voice "de_DE-thorsten-medium"
download_voice "en_US-ryan-medium"
download_voice "ja_JP-hi_fi_captain-medium"

# =====================================
# COMPROBAR OLLAMA
# =====================================

info "Comprobando Ollama..."

if ! curl -fsS "$OLLAMA_URL" >/dev/null 2>&1; then

    info "Iniciando servidor Ollama..."

    nohup ollama serve > "$BASE/ollama.log" 2>&1 &

    for i in $(seq 1 30); do

        if curl -fsS "$OLLAMA_URL" >/dev/null 2>&1; then
            break
        fi

        sleep 2
    done

    curl -fsS "$OLLAMA_URL" >/dev/null 2>&1 \
        || error "No se pudo iniciar Ollama. Revisa ollama.log."
fi

success "Ollama disponible."

# =====================================
# DESCARGAR MODELO BASE
# =====================================

info "Comprobando modelo base Qwen3..."

if ! ollama list | awk 'NR > 1 {print $1}' | grep -Fxq "qwen3.5:4b-mlx"; then
    ollama pull qwen3.5:4b-mlx
else
    success "Qwen3.5 4B-MLX ya está instalado."
fi

# =====================================
# CREAR MODELOS PERSONALIZADOS
# =====================================

info "Creando profesores personalizados..."

ollama create profesor-aleman \
    -f "$MODELS_DIR/Modelfile.aleman"

ollama create profesor-ingles \
    -f "$MODELS_DIR/Modelfile.ingles"

ollama create profesor-japones \
    -f "$MODELS_DIR/Modelfile.japones"

success "Los tres profesores están preparados."

# =====================================
# VERIFICAR DEPENDENCIAS
# =====================================

info "Verificando instalación de Python..."

"$PYTHON" - <<'PY'
import mlx.core as mx
import mlx_whisper
import numpy
import requests
import sounddevice
import soundfile
import piper

print("MLX:", mx.default_device())
print("Whisper: OK")
print("NumPy: OK")
print("Requests: OK")
print("SoundDevice: OK")
print("SoundFile: OK")
print("Piper: OK")
PY

# =====================================
# RESULTADO FINAL
# =====================================

echo ""
echo "=========================================="
echo "          IDIOMALAB INSTALADO"
echo "=========================================="

echo ""
echo "Modelos disponibles:"
ollama list

echo ""
echo "Voces instaladas:"
ls -lh "$VOICE_DIR"/*.onnx

echo ""
echo "Entorno virtual:"
echo "$VENV"

echo ""
echo "Para iniciar IdiomaLab:"
echo ""
echo "cd \"$AUDIO_DIR\""
echo "source .venv312/bin/activate"
echo "python asistente.py"

echo ""
echo "=========================================="
echo "          INSTALACIÓN COMPLETADA"
echo "=========================================="
