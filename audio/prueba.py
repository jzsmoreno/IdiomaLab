import sys

import mlx_whisper

if len(sys.argv) < 2:
    print("Uso: python prueba.py archivo_de_audio")
    sys.exit(1)

audio = sys.argv[1]

print("Procesando audio...")

result = mlx_whisper.transcribe(
    audio,
    path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
    language="German",
    task="transcribe",
)

print("\n--- TRANSCRIPCIÓN ---")
print(result["text"])
