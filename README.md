# 🌍 IdiomaLab — Asistente Personal de Idiomas

Asistente personal para aprender idiomas mediante conversaciones por voz e inteligencia artificial ejecutada localmente.

Repositorio: https://github.com/jzsmoreno/IdiomaLab

El proyecto permite practicar alemán, inglés y japonés mediante una interacción por voz. Utiliza Ollama para generar respuestas, MLX Whisper para reconocer el habla y Piper para sintetizar las respuestas con voces neuronales.

La configuración permite seleccionar el idioma al iniciar el programa y utilizar un profesor personalizado para cada uno.

## ✨ Características

- **Multilingüe:** alemán, inglés y japonés.
- **Interacción por voz:** permite hablar mediante un micrófono y escuchar las respuestas.
- **Reconocimiento de voz:** utiliza MLX Whisper con el modelo Whisper Large V3 Turbo.
- **Inteligencia artificial local:** utiliza Ollama y modelos personalizados basados en Qwen3.5 4B-MLX.
- **Síntesis de voz:** utiliza Piper con modelos ONNX específicos para cada idioma.
- **Modos de aprendizaje:** conversación natural y corrección detallada.
- **Configuración centralizada:** administra modelos, voces, idiomas y dispositivos desde `config.py`.
- **Instalación automatizada:** utiliza un script Bash para preparar el entorno y crear los modelos.

## 🛠️ Tecnologías

| Tecnología | Función |
|---|---|
| Python 3.12 | Lenguaje principal |
| Ollama | Ejecución local de modelos de IA |
| Qwen3.5 4B-MLX | Modelo base de los profesores |
| MLX | Aceleración en Apple Silicon |
| MLX Whisper | Reconocimiento de voz |
| Piper | Síntesis de voz |
| SoundDevice | Grabación y reproducción de audio |
| SoundFile | Lectura y escritura de audio |
| NumPy | Procesamiento de audio |
| FFmpeg | Herramientas de procesamiento multimedia |
| uv | Gestión del entorno y dependencias |

## 💻 Requisitos

- macOS con Apple Silicon (M1, M2, M3, M4 o posterior).
- Git, para clonar el repositorio.
- Python 3.12.
- Homebrew.
- Ollama.
- uv.
- Micrófono y dispositivo de salida de audio.
- Conexión a Internet para descargar modelos y dependencias.

**Nota:** MLX está diseñado para Apple Silicon. Este proyecto no está preparado actualmente para ejecutarse directamente en equipos Intel o Windows.

## 📁 Estructura del proyecto

```text
IdiomaLab/
│
├── config.py
├── install.sh
├── pyproject.toml
├── README.md
├── LICENSE
│
├── models/
│   ├── Modelfile.aleman
│   ├── Modelfile.ingles
│   └── Modelfile.japones
│
├── audio/
│   ├── asistente.py
│   ├── prueba.py
│   ├── conversacion.wav     ← se genera al grabar (ignorado por git)
│   ├── respuesta.wav        ← se genera con Piper (ignorado por git)
│   └── .venv312/            ← entorno virtual creado por install.sh
│
└── voices/                  ← descargado por install.sh (ignorado por git)
    ├── de_DE-thorsten-medium.onnx
    ├── de_DE-thorsten-medium.onnx.json
    ├── en_US-ryan-medium.onnx
    ├── en_US-ryan-medium.onnx.json
    ├── ja_JP-hi_fi_captain-medium.onnx
    └── ja_JP-hi_fi_captain-medium.onnx.json
```

Solo los scripts (`config.py`, `install.sh`, `audio/*.py`), los Modelfiles y los archivos de configuración del proyecto están versionados en el repositorio. El entorno virtual, las voces de Piper, los archivos de audio generados y el `ollama.log` están excluidos mediante `.gitignore`.

Los modelos descargados de Whisper se almacenan en la caché local de Hugging Face:

```text
~/.cache/huggingface/hub/models--mlx-community--whisper-large-v3-turbo/snapshots/
```

## 1. Comprobar el equipo

Consultar la información del sistema:

```bash
sw_vers
uname -m
system_profiler SPHardwareDataType | grep -E "Chip|Memory"
```

Comprobar que la arquitectura sea:

```text
arm64
```

Comprobar Homebrew:

```bash
brew --version
```

Comprobar Ollama:

```bash
ollama --version
```

## 2. Instalar las herramientas necesarias

Si todavía no tienes Homebrew, puedes instalarlo desde:

https://brew.sh/

Instalar las herramientas:

```bash
brew install uv ffmpeg portaudio ollama
```

Si Ollama ya está instalado, no necesitas volver a instalarlo.

## 3. Clonar el proyecto

Clonar el repositorio en tu directorio personal:

```bash
git clone https://github.com/jzsmoreno/IdiomaLab.git ~/IdiomaLab
```

Entrar en el directorio principal:

```bash
cd ~/IdiomaLab
```

El proyecto puede ubicarse en cualquier ruta: `install.sh` calcula la raíz a partir de su propia ubicación, por lo que no necesita rutas absolutas. En este documento se utiliza `~/IdiomaLab` como ejemplo; si clonas en otra carpeta (por ejemplo, `~/Documents/GitHub/IdiomaLab`), sustituye esa ruta en todos los comandos. Para conocer la ruta real de tu copia:

```bash
cd /ruta/a/tu/copia/IdiomaLab && pwd
```

Las carpetas `audio/`, `models/` y `voices/` deben existir antes de ejecutar el instalador. Tras el clonado, `audio/` y `models/` ya contienen archivos versionados; si `voices/` no existe en tu clon, créala:

```bash
mkdir -p ~/IdiomaLab/voices
```

Comprobar la estructura:

```bash
ls -la ~/IdiomaLab
```

## 4. Configurar los modelos de Ollama

El proyecto utiliza Qwen3.5 4B-MLX como modelo base para crear tres profesores personalizados.

| Modelo | Idioma |
|---|---|
| `profesor-aleman` | Alemán |
| `profesor-ingles` | Inglés |
| `profesor-japones` | Japonés |

Los modelos se definen mediante archivos Modelfile independientes:

```text
models/
├── Modelfile.aleman
├── Modelfile.ingles
└── Modelfile.japones
```

Cada archivo contiene las instrucciones específicas del profesor, incluyendo metodología, nivel de aprendizaje, correcciones y temas de práctica.

### Descargar el modelo base

```bash
ollama pull qwen3.5:4b-mlx
```

### Crear los profesores personalizados

```bash
ollama create profesor-aleman \
  -f ~/IdiomaLab/models/Modelfile.aleman

ollama create profesor-ingles \
  -f ~/IdiomaLab/models/Modelfile.ingles

ollama create profesor-japones \
  -f ~/IdiomaLab/models/Modelfile.japones
```

Comprobar los modelos:

```bash
ollama list
```

Probar individualmente:

```bash
ollama run profesor-aleman
ollama run profesor-ingles
ollama run profesor-japones
```

## 5. Instalación automatizada

El proyecto incluye `install.sh`, un script Bash que automatiza la preparación del entorno.

Se encarga de:

- Comprobar la estructura del proyecto (`audio/`, `models/`, `voices/`, `config.py` y `audio/asistente.py`).
- Comprobar macOS y Apple Silicon.
- Instalar `uv`, `ffmpeg`, `portaudio` y, si falta, Ollama mediante Homebrew.
- Instalar Python 3.12 con `uv`.
- Crear el entorno virtual en `audio/.venv312`.
- Instalar las dependencias de Python (`mlx`, `mlx-whisper`, `numpy`, `requests`, `sounddevice`, `soundfile` y `piper-tts[ja]`).
- Descargar el modelo Whisper Large V3 Turbo en la caché de Hugging Face.
- Descargar las voces de Piper en `voices/`.
- Comprobar e iniciar Ollama si es necesario (el registro se guarda en `ollama.log`).
- Descargar el modelo base Qwen3.5 4B-MLX.
- Crear los tres profesores personalizados.
- Verificar las dependencias instaladas y mostrar las instrucciones de arranque.

### Ejecutar el instalador

Desde el directorio principal:

```bash
cd ~/IdiomaLab
```

Dar permisos de ejecución:

```bash
chmod +x install.sh
```

Ejecutar:

```bash
./install.sh
```

**Importante:** el instalador necesita conexión a Internet durante la primera ejecución. Las descargas pueden ocupar varios GB dependiendo de los modelos y las dependencias.

Si ya tienes archivos descargados, el script comprueba algunos de ellos para evitar descargas innecesarias.

## 6. Configuración centralizada

El archivo `config.py` contiene los parámetros principales del proyecto.

Permite configurar:

- Directorios del proyecto (`BASE`, `AUDIO_DIR` y `VOICE_DIR`).
- Idiomas disponibles.
- Modelos de Ollama.
- Idiomas de transcripción de Whisper.
- Modelos de voz de Piper.
- Dirección de la API de Ollama.
- Parámetros de conexión.
- Dispositivos de entrada y salida de audio.
- Repositorio y ruta local del modelo de Whisper.

Ejemplo de configuración de idiomas:

```python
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
```

La ruta de cada voz se resuelve automáticamente con `get_language_config()`, que combina `VOICE_DIR` con el archivo indicado en `voice` y añade la clave `voice_path`.

Las rutas principales se definen así:

```python
BASE = Path(__file__).resolve().parent

AUDIO_DIR = BASE / "audio"
VOICE_DIR = BASE / "voices"
```

Por eso el proyecto funciona desde cualquier ubicación: `BASE` siempre apunta al directorio donde se encuentra `config.py`.

La configuración completa se encuentra en `config.py`.

## 7. Ejecutar el asistente

Entrar en el directorio de audio:

```bash
cd ~/IdiomaLab/audio
```

Activar el entorno virtual:

```bash
source .venv312/bin/activate
```

Ejecutar:

```bash
python asistente.py
```

También puedes ejecutarlo sin activar el entorno, usando directamente el intérprete del entorno virtual:

```bash
~/IdiomaLab/audio/.venv312/bin/python ~/IdiomaLab/audio/asistente.py
```

Al iniciar aparecerá un menú para seleccionar el idioma.

### Selección de idioma

```text
=============================================
🌍 PROFESOR PERSONAL DE IDIOMAS
=============================================

Selecciona el idioma que deseas practicar:

1. Alemán
2. Inglés
3. Japonés

0. Salir

Selecciona una opción:
```

El asistente utilizará automáticamente el modelo de Ollama, el idioma de Whisper y la voz de Piper correspondientes a la selección.

## 🎙️ Comandos del asistente

| Comando | Función |
|---|---|
| ENTER | Grabar audio y conversar |
| Escribir texto | Enviar un mensaje directamente |
| `modo profesor` | Activar correcciones detalladas |
| `modo conversación` | Priorizar la conversación natural |
| `reiniciar` | Borrar el historial de conversación |
| `salir` | Finalizar el programa |

## 🔍 Verificación de la instalación

Activa primero el entorno virtual para que los comandos siguientes usen las dependencias correctas:

```bash
cd ~/IdiomaLab/audio
source .venv312/bin/activate
```

### Python

```bash
python --version
```

### Dependencias

```bash
python -c "import mlx.core, mlx_whisper, numpy, requests, sounddevice, soundfile, piper; print('Dependencias OK')"
```

### Dispositivos de audio

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

### Ollama

```bash
ollama list
```

### API de Ollama

```bash
curl http://localhost:11434/api/tags
```

### Modelos de voz

```bash
ls -lh ~/IdiomaLab/voices/
```

### Estructura del proyecto

```bash
ls -la ~/IdiomaLab
ls -la ~/IdiomaLab/audio
ls -la ~/IdiomaLab/models
```

### Modelo de Whisper

```bash
ls -la ~/.cache/huggingface/hub/models--mlx-community--whisper-large-v3-turbo/snapshots/
```

### Transcripción de un archivo de prueba

`audio/prueba.py` es un script auxiliar que transcribe un archivo de audio con Whisper (en alemán), sin necesidad de usar el micrófono:

```bash
cd ~/IdiomaLab/audio
source .venv312/bin/activate
python prueba.py /ruta/a/tu/archivo.m4a
```

## ⚙️ Configuración de audio

El programa identifica los dispositivos de audio mediante sus nombres.

Por defecto utiliza:

```python
INPUT_DEVICE_NAME = "Micrófono externo"
OUTPUT_DEVICE_NAME = "Auriculares externos"
```

Si tus dispositivos tienen otros nombres, modifica estas variables en `config.py`.

La comparación no distingue mayúsculas de minúsculas y se hace por coincidencia parcial del nombre del dispositivo, por lo que basta con indicar una parte representativa, como `"micrófono"` o `"airpods"`.

Para consultar los dispositivos disponibles:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

## 🧰 Solución de problemas

### Ollama no responde

Comprueba que el servidor esté funcionando:

```bash
curl http://localhost:11434/api/tags
```

Si no está iniciado:

```bash
ollama serve
```

El instalador crea el registro del servidor en `~/IdiomaLab/ollama.log` cuando lo inicia automáticamente:

```bash
tail -n 50 ~/IdiomaLab/ollama.log
```

### No encuentro un modelo personalizado

Comprueba los modelos disponibles:

```bash
ollama list
```

Si falta alguno, vuelve a crearlo utilizando su Modelfile:

```bash
cd ~/IdiomaLab
ollama create profesor-aleman -f models/Modelfile.aleman
ollama create profesor-ingles -f models/Modelfile.ingles
ollama create profesor-japones -f models/Modelfile.japones
```

### El instalador se detiene con «No existe voices/»

`voices/` no contiene archivos versionados (las voces están en `.gitignore`). Créala y vuelve a ejecutar el instalador:

```bash
mkdir -p ~/IdiomaLab/voices
cd ~/IdiomaLab
./install.sh
```

### No encuentro el micrófono o los auriculares

Consulta los dispositivos:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

Comprueba los nombres configurados en `config.py`.

### No encuentro una voz de Piper

Comprueba los archivos:

```bash
ls -lh ~/IdiomaLab/voices/
```

Cada voz necesita sus dos archivos:

```text
modelo.onnx
modelo.onnx.json
```

Si falta alguna, descárgala de nuevo:

```bash
cd ~/IdiomaLab
./install.sh
```

O manualmente, con el intérprete del entorno virtual:

```bash
~/IdiomaLab/audio/.venv312/bin/python -m piper.download_voices \
  --data-dir ~/IdiomaLab/voices \
  de_DE-thorsten-medium
```

### Problemas con MLX

Comprueba que estás utilizando Apple Silicon:

```bash
uname -m
```

Debe devolver:

```text
arm64
```

Comprueba MLX:

```bash
python -c "import mlx.core as mx; print(mx.default_device())"
```

## 📚 Licencias

Este proyecto integra diferentes herramientas y modelos de terceros.

Consulta sus respectivas licencias antes de distribuirlos o utilizarlos comercialmente:

- Ollama: https://github.com/ollama/ollama
- Qwen: https://github.com/QwenLM
- MLX: https://github.com/ml-explore/mlx
- MLX Whisper: https://github.com/ml-explore/mlx-examples
- Piper: https://github.com/OHF-Voice/piper1-gpl
- Whisper: https://github.com/openai/whisper

Las voces de Piper tienen licencias individuales que deben revisarse por separado.

## 🙏 Agradecimientos

- Ollama por permitir ejecutar modelos de inteligencia artificial localmente.
- Qwen por proporcionar los modelos de lenguaje.
- MLX por facilitar la aceleración en Apple Silicon.
- Whisper por el reconocimiento de voz.
- Piper por la síntesis neuronal de voz.

---

Proyecto personal para el aprendizaje de idiomas mediante inteligencia artificial local.
