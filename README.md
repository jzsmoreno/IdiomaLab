
# 🌍 Asistente Personal de Idiomas

Asistente personal para aprender idiomas mediante conversaciones por voz e inteligencia artificial ejecutada localmente.

El proyecto permite practicar alemán, inglés y japonés mediante una interacción por voz. Utiliza Ollama para generar respuestas, MLX Whisper para reconocer el habla y Piper para sintetizar las respuestas con voces neuronales.

La configuración permite seleccionar el idioma al iniciar el programa y utilizar un profesor personalizado para cada uno.

## ✨ Características

- **Multilingüe:** alemán, inglés y japonés.
- **Interacción por voz:** permite hablar mediante un micrófono y escuchar las respuestas.
- **Reconocimiento de voz:** utiliza MLX Whisper con el modelo Whisper Large V3 Turbo.
- **Inteligencia artificial local:** utiliza Ollama y modelos personalizados basados en Qwen3 4B.
- **Síntesis de voz:** utiliza Piper con modelos ONNX específicos para cada idioma.
- **Modos de aprendizaje:** conversación natural y corrección detallada.
- **Configuración centralizada:** administra modelos, voces, idiomas y dispositivos desde `config.py`.
- **Instalación automatizada:** utiliza un script Bash para preparar el entorno y crear los modelos.

## 🛠️ Tecnologías

| Tecnología | Función |
|---|---|
| Python 3.12 | Lenguaje principal |
| Ollama | Ejecución local de modelos de IA |
| Qwen3 4B | Modelo base de los profesores |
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
- Python 3.12.
- Homebrew.
- Ollama.
- uv.
- Micrófono y dispositivo de salida de audio.
- Conexión a Internet para descargar modelos y dependencias.

**Nota:** MLX está diseñado para Apple Silicon. Este proyecto no está preparado actualmente para ejecutarse directamente en equipos Intel o Windows.

## 📁 Estructura del proyecto

```text
idiomas/
│
├── config.py
├── install.sh
├── README.md
│
├── models/
│   ├── Modelfile.aleman
│   ├── Modelfile.ingles
│   └── Modelfile.japones
│
├── audio/
│   ├── asistente.py
│   └── .venv312/
│
└── voices/
    ├── de_DE-thorsten-medium.onnx
    ├── de_DE-thorsten-medium.onnx.json
    ├── en_US-ryan-medium.onnx
    ├── en_US-ryan-medium.onnx.json
    ├── ja_JP-hi_fi_captain-medium.onnx
    └── ja_JP-hi_fi_captain-medium.onnx.json
```

Los modelos descargados de Whisper se almacenan en la caché local de Hugging Face.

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

## 3. Crear el proyecto

Crear los directorios:

```bash
mkdir -p ~/IA/idiomas/audio
mkdir -p ~/IA/idiomas/voices
mkdir -p ~/IA/idiomas/models
```

Entrar en el directorio principal:

```bash
cd ~/IA/idiomas
```

## 4. Configurar los modelos de Ollama

El proyecto utiliza Qwen3 4B como modelo base para crear tres profesores personalizados.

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
ollama pull qwen3:4b
```

### Crear los profesores personalizados

```bash
ollama create profesor-aleman \
  -f ~/IA/idiomas/models/Modelfile.aleman

ollama create profesor-ingles \
  -f ~/IA/idiomas/models/Modelfile.ingles

ollama create profesor-japones \
  -f ~/IA/idiomas/models/Modelfile.japones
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

- Comprobar macOS y Apple Silicon.
- Instalar las herramientas necesarias mediante Homebrew.
- Instalar Python 3.12.
- Crear el entorno virtual.
- Instalar las dependencias de Python.
- Descargar Whisper.
- Descargar las voces de Piper.
- Comprobar e iniciar Ollama si es necesario.
- Descargar Qwen3 4B.
- Crear los tres profesores personalizados.
- Verificar las dependencias instaladas.

### Ejecutar el instalador

Desde el directorio principal:

```bash
cd ~/IA/idiomas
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

- Directorios del proyecto.
- Idiomas disponibles.
- Modelos de Ollama.
- Idiomas de transcripción de Whisper.
- Modelos de voz de Piper.
- Dirección de la API de Ollama.
- Parámetros de conexión.
- Dispositivos de entrada y salida de audio.

Ejemplo de configuración de idiomas:

```python
LANGUAGES = {
    "1": {
        "name": "Alemán",
        "code": "German",
        "model": "profesor-aleman",
        "whisper": "German",
        "voice": "de_DE-thorsten-medium.onnx",
    },
    "2": {
        "name": "Inglés",
        "code": "English",
        "model": "profesor-ingles",
        "whisper": "English",
        "voice": "en_US-ryan-medium.onnx",
    },
    "3": {
        "name": "Japonés",
        "code": "Japanese",
        "model": "profesor-japones",
        "whisper": "Japanese",
        "voice": "ja_JP-hi_fi_captain-medium.onnx",
    },
}
```

La configuración completa se encuentra en `config.py`.

## 7. Ejecutar el asistente

Entrar en el directorio de audio:

```bash
cd ~/IA/idiomas/audio
```

Activar el entorno virtual:

```bash
source .venv312/bin/activate
```

Ejecutar:

```bash
python asistente.py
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

### Python

```bash
python --version
```

### Dependencias

```bash
python -c "import mlx, mlx_whisper, numpy, requests, sounddevice, soundfile, piper; print('Dependencias OK')"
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
ls -lh ~/IA/idiomas/voices/
```

### Estructura del proyecto

```bash
ls -la ~/IA/idiomas
ls -la ~/IA/idiomas/audio
ls -la ~/IA/idiomas/models
```

## ⚙️ Configuración de audio

El programa identifica los dispositivos de audio mediante sus nombres.

Por defecto utiliza:

```python
INPUT_DEVICE_NAME = "Micrófono externo"
OUTPUT_DEVICE_NAME = "Auriculares externos"
```

Si tus dispositivos tienen otros nombres, modifica estas variables en `config.py`.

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

### No encuentro un modelo personalizado

Comprueba los modelos disponibles:

```bash
ollama list
```

Si falta alguno, vuelve a crearlo utilizando su Modelfile.

### No encuentro el micrófono o los auriculares

Consulta los dispositivos:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

Comprueba los nombres configurados en `config.py`.

### No encuentro una voz de Piper

Comprueba los archivos:

```bash
ls -lh ~/IA/idiomas/voices/
```

Cada voz necesita sus dos archivos:

```text
modelo.onnx
modelo.onnx.json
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
