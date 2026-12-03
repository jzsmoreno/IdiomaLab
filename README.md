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
├── conocimiento.py      ← biblioteca de conocimiento (PDFs)
├── install.sh
├── pyproject.toml
├── README.md
├── LICENSE
│
├── conocimientos/       ← PDFs del estudiante (ignorados por git)
│
├── recursos/
│   ├── stopwords.json   ← palabras vacías del grafo (es · en · de)
│   └── prompts.json     ← prompts internos por profesor (resumen, biblioteca…)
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

Solo los scripts (`config.py`, `conocimiento.py`, `install.sh`, `audio/*.py`), los recursos (`recursos/stopwords.json`, `recursos/prompts.json`), los Modelfiles y los archivos de configuración del proyecto están versionados en el repositorio. El entorno virtual, las voces de Piper, los PDFs de la biblioteca (`conocimientos/*.pdf`), los archivos de audio generados y el `ollama.log` están excluidos mediante `.gitignore`.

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
- Parámetros de conexión (incluido `OLLAMA_TIMEOUT`).
- Límite opcional de tokens por respuesta (`OLLAMA_NUM_PREDICT`).
- Presupuesto del historial enviado a Ollama (`MAX_HISTORY_CHARS`).
- Estado inicial del conocimiento (`KNOWLEDGE_ENABLED`, desactivado por defecto).
- Descarga automática de otros modelos para liberar RAM (`OLLAMA_UNLOAD_OTHERS`).
- Liberación del modelo por inactividad (`OLLAMA_KEEP_ALIVE = "5m"`).
- Longitud máxima de respuesta (`OLLAMA_NUM_PREDICT = 250`, respuestas cortas).
- Razonamiento del modelo (`OLLAMA_THINKING = False`, respuestas más rápidas).
- Memoria de la sesión (`MAX_HISTORY_DIALOGS = 50`; los turnos antiguos se resumen).
- Prompts internos por profesor (`recursos/prompts.json`: resumen de sesión, traducción, contexto de biblioteca, etiquetas), para no mezclar idiomas.
- Traducción de instrucciones con el **mismo modelo del profesor** (`TRANSLATE_INSTRUCTIONS = True`; sin modelos extra).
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

El profesor responde siempre en su idioma, aunque el estudiante escriba o hable en español: si es necesario, el mismo modelo traduce primero la instrucción (ver «Traducción de instrucciones» en la solución de problemas).

### Idioma de traducción

Después de elegir el idioma que practicas, el asistente pregunta a qué idioma deben traducirse las respuestas del profesor (tu idioma como estudiante):

```text
=============================================
📝 IDIOMA DE TRADUCCIÓN
=============================================

¿A qué idioma quieres que se traduzcan las respuestas del profesor?

1. Español
2. English
3. Deutsch
4. 日本語

0. Automático (detectar el idioma de cada mensaje)

Selecciona una opción [0]:
```

- **`0` o ENTER**: se mantiene el comportamiento anterior: el idioma se detecta en cada mensaje (modelo en JSON + stopwords).
- **Opción fijada**: solo cambia **la traducción de la respuesta del profesor** (`📝 Traducción (ayuda)`), que se hace siempre a ese idioma aunque la detección del turno diga otra cosa. **No afecta a tus mensajes**: se siguen traduciendo al idioma del profesor según la detección de siempre.
- Si fijas el mismo idioma que el profesor (por ejemplo, English con el profesor de inglés), no se muestra traducción de ayuda.
- Se puede fijar de antemano en `config.py` con `STUDENT_LANGUAGE = "es"` (`"es"`, `"en"`, `"de"`, `"ja"`; `None` = preguntar al iniciar).
- La selección se refleja al arrancar: `Traducción de la respuesta: al Español (fijado)` o `Traducción de la respuesta: visible (no se guarda)` en automático.

## 🎙️ Comandos del asistente

Los comandos se ejecutan al instante: no se envían al profesor.

### Memoria de la sesión

El asistente recuerda hasta 50 diálogos por sesión (`MAX_HISTORY_DIALOGS`). Cuando la conversación supera el presupuesto de contexto (`MAX_HISTORY_CHARS`), los turnos más antiguos se resumen automáticamente en español y ese resumen se envía al profesor como memoria, sin contaminar el historial. El comando `reiniciar` (o `limpiar`, `borrar historial`, `nueva conversación`…) borra también la memoria.

| Comando | Función |
|---|---|
| ENTER | Grabar audio y conversar |
| Escribir texto | Enviar un mensaje directamente |
| `ayuda` | Mostrar la lista de comandos |
| `modo profesor` | Activar correcciones detalladas |
| `modo conversación` | Priorizar la conversación natural |
| `biblioteca` | Gestionar los PDFs de conocimiento |
| `listar` · `agregar <ruta>` · `quitar <n>` · `buscar <texto>` · `grafo [borrar]` | Atajos directos de la biblioteca |
| `biblioteca estado` · `biblioteca activar` · `biblioteca desactivar` | Consultar / activar / desactivar el uso del grafo (desactivado por defecto) |
| `repetir` · `repetir lento` | Volver a oír la última respuesta del profesor (lento = pronunciación pausada) |
| `dialogos` | Ver la conversación numerada para elegir qué escuchar |
| `escuchar <n>` · `escuchar lento <n>` | Oír el diálogo número `n` (el tuyo o el del profesor) |
| `<n>` | Atajo de `escuchar <n>`: escribe solo el número del diálogo (p. ej. `2` o `lento 2`) |
| `pronunciar <texto>` · `pronunciar lento <texto>` | Oír cómo se pronuncia un texto con la voz del profesor |
| `reiniciar` | Empezar de cero: borra el historial y la memoria de la sesión. Alias: `reset`, `clear`, `limpiar`, `limpiar historial`, `borrar historial`, `nueva conversación`, `nueva sesión`, `empezar de nuevo` |
| `salir` | Finalizar el programa |

### Pronunciación de los diálogos

Los diálogos guardados en la sesión se pueden escuchar con la voz del profesor (Piper):

```text
dialogos
  DIÁLOGOS DE LA SESIÓN (escribe el número, «escuchar <n>» o «lento <n>»):
    [1] Tú: Hello, explain the present perfect.
    [2] Profesor: The present perfect connects past and now.

escuchar 2          → reproduce la respuesta del profesor («🔊 [2] Profesor: …»)
escuchar lento 2    → la misma frase, más despacio (--length-scale)
2                   → atajo: reproduce el diálogo 2
lento 2             → atajo: reproduce el diálogo 2 despacio
repetir             → repite la última respuesta del profesor
pronunciar lento present perfect   → pronunciación pausada de un texto
lento present perfect              → atajo del anterior
```

- Solo habla: no envía nada al profesor, no gasta tokens y no modifica el historial.
- Los mensajes de la conversación se numeran en pantalla (`[1]`, `[2]`, …): escribe ese número para volver a oírlo, sin necesidad de ejecutar `dialogos`.
- Los textos que escuchas son los que están en la conversación, es decir, ya en el idioma del profesor (tu frase traducida cuando hiciste la pregunta en español).
- La velocidad del modo lento se ajusta con `PRONUNCIATION_SLOW_SCALE` en `config.py` (más alto = más lento; 1.4 por defecto).

### Autocompletado y sugerencias de comandos

- **TAB** completa comandos y subcomandos: `escu` + TAB → `escuchar `, `biblioteca a` + TAB → `biblioteca agregar `, `repr` + TAB → `repetir `. También ofrece `lento `, `escuchar lento `, `repetir lento` y `pronunciar lento `.
- Si escribes un comando a medias o con una errata (`ayudame`, `pronun`, `busca`, `dialogso`), el asistente responde «🤔 ¿Querías decir …?» y no envía nada al profesor.
- Las frases normales no se interceptan: si el texto no se parece a ningún comando, se envía al profesor como siempre.
- La ayuda (`ayuda`), el autocompletado y las sugerencias salen de una única lista (`COMMANDS` en `audio/asistente.py`), así que siempre están sincronizados.

## 📚 Biblioteca de conocimiento

El profesor puede apoyarse en documentos propios (apuntes, gramáticas, listas de vocabulario...) guardados como PDFs en la carpeta `conocimientos/` del proyecto.

Con esos PDFs el asistente construye un **grafo de conocimiento**: los fragmentos de texto y los conceptos que aparecen en ellos (términos y expresiones como «present perfect») son los nodos, y las menciones y co-ocurrencias entre ellos son las conexiones del grafo.

Por defecto el grafo está **desactivado**: el profesor responde sin usar la biblioteca. Actívalo con `biblioteca activar` (queda guardado en `conocimientos/estado.json`), apágalo con `biblioteca desactivar` y consulta el estado con `biblioteca estado`. Para activarlo de forma permanente desde el código, pon `KNOWLEDGE_ENABLED = True` en `config.py`.

Cuando el conocimiento está activado, en cada turno el asistente activa los conceptos de tu frase y recorre el grafo para recuperar los fragmentos más relacionados (incluidos los que no repiten literalmente tus palabras) y los envía al profesor como contexto, junto con los conceptos relacionados. Todo el proceso es local (sin conexión a Internet) y el historial de la conversación no se contamina con el contexto.

El grafo se guarda en `conocimientos/grafo.json` junto con una firma de los PDFs: al arrancar se carga al instante y solo se reconstruye si añades, quitas o modificas algún documento.

### Añadir PDFs desde el asistente

```text
biblioteca agregar /ruta/al/archivo.pdf
biblioteca listar
biblioteca buscar present perfect
biblioteca grafo
biblioteca grafo borrar
biblioteca quitar 1
```

### Gestionar la biblioteca sin abrir el asistente

```bash
cd ~/IdiomaLab
audio/.venv312/bin/python conocimiento.py listar
audio/.venv312/bin/python conocimiento.py agregar /ruta/al/archivo.pdf
audio/.venv312/bin/python conocimiento.py buscar "future forms"
audio/.venv312/bin/python conocimiento.py grafo
audio/.venv312/bin/python conocimiento.py grafo borrar
audio/.venv312/bin/python conocimiento.py quitar 1
```

Notas:

- Los PDFs se copian a `conocimientos/`; el original no se modifica.
- Las palabras vacías del grafo viven en `recursos/stopwords.json` (agrupadas por idioma: `es`, `en`, `de`); puedes ampliarlas o reducirlas sin tocar el código y el grafo se reconstruye automáticamente.
- El grafo se guarda en `conocimientos/grafo.json` (ignorado por git) y se carga al iniciar el asistente. Para borrarlo y liberar espacio: `biblioteca grafo borrar` (o `conocimiento.py grafo borrar`); se reconstruirá en la próxima consulta. El archivo también sirve para visualizar el grafo con herramientas externas.
- El estado activado/desactivado del conocimiento se guarda en `conocimientos/estado.json` (ignorado por git); `biblioteca estado` lo muestra.
- Los documentos con contraseña no se pueden indexar.
- Si un PDF es un escaneo sin capa de texto, no se podrá extraer contenido.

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

### Ollama tarda demasiado: «Read timed out»

El asistente espera como máximo `OLLAMA_TIMEOUT` segundos (600 por defecto) a que el profesor termine de responder. Si tu equipo va lento o la respuesta es muy larga, verás:

```text
Error: HTTPConnectionPool(host='localhost', port=11434): Read timed out. (read timeout=600)
```

Opciones, de menor a mayor impacto:

1. Repetir la frase (el modelo ya está cargado en memoria).
2. Acortar la pregunta o dividirla en partes.
3. Limitar la longitud de las respuestas en `config.py`:

   ```python
   OLLAMA_NUM_PREDICT = 400  # 0 = sin límite
   ```

4. Subir el tiempo de espera:

   ```python
   OLLAMA_TIMEOUT = 900
   ```

5. Comprobar el estado del modelo y la memoria disponible (Whisper + Piper + el modelo de Ollama comparten RAM):

   ```bash
   ollama ps
   ```

6. Reducir el contexto inyectado de la biblioteca en `conocimiento.py`:

   ```python
   CONTEXT_RESULTS = 2
   CONTEXT_MAX_CHARS = 1800
   ```

El historial que se envía al profesor se recorta automáticamente a `MAX_HISTORY_CHARS` caracteres (`config.py`) para no desbordar `num_ctx`.

### Traducción de instrucciones (mismo modelo)

El estudiante puede escribir o hablar en español: el **mismo modelo del profesor** (qwen3.5 4B-MLX) traduce primero la instrucción a su idioma con un prompt específico por profesor (clave `traduccion` en `recursos/prompts.json`) y **solo la traducción pasa a la conversación**, de modo que el profesor responde en su idioma sin mezclas. No se descarga ni se carga ningún modelo extra.

- Antes de decidir, se comprueba el idioma con el **mismo modelo** en modo JSON estructurado (`format: "json"`, `LANGUAGE_CHECK_MODEL = True`): responde `{"idioma": "es"}` y solo se traduce si es distinto al del profesor.
- Si esa comprobación falla (modelo ocupado, JSON inválido), la detección local actúa como red de seguridad: stopwords de `recursos/stopwords.json` y alfabetos (kana/kanji para japonés). Si alguna de las dos señales ve otro idioma, **se traduce igualmente**: una clasificación dudosa nunca bloquea la traducción.
- El asistente muestra en cada turno qué idioma detecta: `🌐 Idioma del estudiante: es · profesor: en`, y después `🌐 Traducido al …` cuando traduce.
- La selección del idioma de traducción de la ayuda (`📝 IDIOMA DE TRADUCCIÓN`) no interviene aquí: el mensaje del alumno se traduce al idioma del profesor según el idioma detectado, como siempre.
- Whisper transcribe en **modo automático** (`WHISPER_LANGUAGE = None`), así puedes hablar en español aunque el profesor sea de otro idioma. Con `WHISPER_LANGUAGE = "profesor"` se fuerza el idioma del profesor.
- Para desactivarla: `TRANSLATE_INSTRUCTIONS = False`.
- Para usar otro modelo como traductor (opcional): `TRANSLATOR_MODEL = "otro-modelo"` (por defecto `""` = mismo modelo del profesor).
- Comprobación del idioma: `LANGUAGE_CHECK_MODEL` (modelo en JSON o detección local), `LANGUAGE_CHECK_NUM_PREDICT = 40`, `LANGUAGE_CHECK_TIMEOUT = 30`.
- Si la traducción falla (modelo ocupado, etc.), se envía el mensaje original y la clase continúa.

### Traducción de la respuesta (ayuda)

Después de cada respuesta se muestra su traducción al idioma del estudiante:

```text
[2] 👨‍🏫 Profesor: The present perfect connects a past action to now...
📝 Traducción (ayuda): El present perfect conecta una acción pasada con el presente...
```

- Usa el mismo modelo y el prompt `traduccion_ayuda` de `recursos/prompts.json` (placeholder `{idioma}`).
- El idioma destino es el que fijaste al iniciar; si elegiste «Automático» se usa el detectado en el turno. Con `STUDENT_LANGUAGE` en `config.py` queda fijado sin preguntar.
- **No se guarda en ningún historial**: ni en los mensajes que recibe el modelo, ni en el resumen de la sesión, ni en la memoria; solo se imprime por pantalla.
- Tampoco se sintetiza por voz: el audio sigue siendo la respuesta original del profesor.
- Se omite si el estudiante ya habla el idioma del profesor.
- Desactivar con `SHOW_ANSWER_TRANSLATION = False`; límite de tokens `ANSWER_TRANSLATION_NUM_PREDICT = 300`.

### El modelo de Ollama tarda mucho en cargar

Cada profesor ocupa ~4 GB de memoria. Si cambias de idioma varias veces, Ollama puede acumular modelos cargados hasta agotar la RAM y empezar a usar swap, lo que ralentiza la carga y las respuestas.

Comprueba qué modelos están cargados:

```bash
ollama ps
```

El asistente está configurado para usar **un solo modelo a la vez**:

- El modelo se libera tras 5 minutos de inactividad (`OLLAMA_KEEP_ALIVE = "5m"`).
- Al arrancar, los otros profesores que estén cargados se descargan (`OLLAMA_UNLOAD_OTHERS = True`); nunca se carga un modelo solo para descargarlo.
- `liberar` descarga de la memoria los modelos cargados en ese momento:

```text
liberar
```

o desde la terminal:

```bash
ollama stop profesor-aleman
```

El asistente muestra el tiempo de carga del modelo («Modelo cargado correctamente en X s»); si supera los 20 segundos, avisa y sugiere liberar memoria.

### Las respuestas tardan o llegan vacías

El modelo Qwen3.5 puede dedicar su presupuesto de tokens a razonar (`thinking`) y devolver el texto final vacío o muy lento. Por eso el asistente envía `think: false` (`OLLAMA_THINKING = False`) y limita la respuesta a ~250 tokens (`OLLAMA_NUM_PREDICT = 250`), con instrucciones de brevedad en los Modelfiles.

Si quieres respuestas más largas:

```python
OLLAMA_NUM_PREDICT = 0  # sin límite
```

Si prefieres que el modelo razone antes de responder (más lento):

```python
OLLAMA_THINKING = True
```

Además, tras 5 minutos de inactividad el modelo se descarga (`OLLAMA_KEEP_ALIVE = "5m"`), así que la primera respuesta después de ese tiempo incluye la recarga (~4 GB). Si prefieres respuestas inmediatas y tienes RAM suficiente, súbelo (`"15m"`) o usa `-1` para mantenerlo siempre cargado.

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
