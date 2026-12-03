import json
import logging
import re
import shutil
import sys
from datetime import datetime
from math import log
from pathlib import Path

# =====================================
# IMPORTAR CONFIGURACIÓN
# =====================================

BASE = Path(__file__).resolve().parent

if not (BASE / "config.py").exists():
    raise FileNotFoundError(f"No encuentro config.py en: {BASE}")

sys.path.insert(0, str(BASE))

from config import (
    GRAPH_FILE,
    KNOWLEDGE_DIR,
    KNOWLEDGE_ENABLED,
    KNOWLEDGE_STATE_FILE,
    PROMPTS_FILE,
    STOPWORDS_FILE,
)

# Silenciar avisos de PDFs con punteros imperfectos (pypdf sigue extrayendo el texto)
logging.getLogger("pypdf").setLevel(logging.ERROR)

# =====================================
# CONFIGURACIÓN DE LA BIBLIOTECA
# =====================================

# Tamaño máximo de cada fragmento de texto indexado
MAX_CHUNK_CHARS = 1200
CHUNK_OVERLAP = 150

# Fragmentos y caracteres máximo al construir el contexto del profesor
CONTEXT_RESULTS = 3
CONTEXT_MAX_CHARS = 2500

# Expansión del grafo de conocimiento
GRAPH_DAMPING = 0.5  # peso de los conceptos vecinos (un salto)
CONCEPT_RESULTS = 8  # conceptos semilla considerados por consulta
RELATED_RESULTS = 6  # conceptos relacionados que se muestran al profesor
RELATED_CHUNK_CONCEPTS = 6  # conceptos que se muestran por fragmento

# =====================================
# STOPWORDS
# =====================================


def _load_stopwords(path):

    data = json.loads(path.read_text(encoding="utf-8"))

    words = set()

    for entries in data.get("idiomas", {}).values():
        words.update(str(entry).lower() for entry in entries)

    return words


if not STOPWORDS_FILE.exists():
    raise FileNotFoundError(f"No encuentro el archivo de stopwords: {STOPWORDS_FILE}")

# Palabras vacías que no forman parte del grafo
STOPWORDS = _load_stopwords(STOPWORDS_FILE)


def _load_prompts(path):

    if not path.exists():
        return {}

    try:

        data = json.loads(path.read_text(encoding="utf-8"))

    except Exception:
        return {}

    return data.get("idiomas", {})


PROMPTS = _load_prompts(PROMPTS_FILE)


def get_prompt(model, key, default=""):

    entries = PROMPTS.get(model, {})
    value = entries.get(key)

    return value if value else default


# =====================================
# ESTADO DEL CONOCIMIENTO
# =====================================


def _load_knowledge_state():

    if not KNOWLEDGE_STATE_FILE.exists():
        return KNOWLEDGE_ENABLED

    try:

        data = json.loads(KNOWLEDGE_STATE_FILE.read_text(encoding="utf-8"))

        return bool(data.get("conocimiento", KNOWLEDGE_ENABLED))

    except Exception:
        return KNOWLEDGE_ENABLED


def _save_knowledge_state(enabled):

    KNOWLEDGE_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

    KNOWLEDGE_STATE_FILE.write_text(
        json.dumps({"conocimiento": enabled}, ensure_ascii=False),
        encoding="utf-8",
    )


knowledge_enabled = _load_knowledge_state()


def is_enabled():

    return knowledge_enabled


def enable():

    global knowledge_enabled

    knowledge_enabled = True
    _save_knowledge_state(True)

    return knowledge_enabled


def disable():

    global knowledge_enabled

    knowledge_enabled = False
    _save_knowledge_state(False)

    return knowledge_enabled

# Encabezado del contexto que se envía al profesor
CONTEXT_HEADER = (
    "INFORMACIÓN DE LA BIBLIOTECA DEL ESTUDIANTE\n"
    "Los siguientes fragmentos provienen de PDFs que el estudiante ha añadido "
    "a su biblioteca personal.\n"
    "Úsalos como referencia para tus explicaciones y ejemplos cuando estén "
    "relacionados con el mensaje del estudiante, indicando de qué documento "
    "procede la información.\n"
    "Si no aportan nada relevante, ignóralos y responde con normalidad."
)

# Etiqueta de los conceptos relacionados (se sobreescribe por idioma en prompts.json)
RELATED_LABEL = "Conceptos relacionados en la biblioteca: "

# Grafo de conocimiento en memoria (se reconstruye si cambian los documentos)
graph_nodes = {}
graph_edges = {}
graph_adjacency = {}
concept_frequency = {}
graph_chunk_count = 0
graph_signature = None

# =====================================
# GESTIÓN DE LA BIBLIOTECA
# =====================================


def ensure_knowledge_dir():

    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)


def _pdf_paths():

    ensure_knowledge_dir()

    return sorted(
        KNOWLEDGE_DIR.glob("*.pdf"),
        key=lambda path: path.name.lower(),
    )


def list_pdfs():

    documents = []

    for path in _pdf_paths():

        stat = path.stat()

        documents.append(
            {
                "name": path.name,
                "path": path,
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime),
            }
        )

    return documents


def add_pdf(path):

    source = Path(path).expanduser()

    if not source.exists():
        raise FileNotFoundError(f"No encuentro el archivo: {source}")

    if source.suffix.lower() != ".pdf":
        raise ValueError(f"El archivo no es un PDF: {source.name}")

    with source.open("rb") as handle:
        header = handle.read(5)

    if header != b"%PDF-":
        raise ValueError(f"El archivo no parece un PDF válido: {source.name}")

    ensure_knowledge_dir()

    destination = KNOWLEDGE_DIR / source.name
    counter = 2

    while destination.exists():
        destination = KNOWLEDGE_DIR / f"{source.stem}-{counter}{source.suffix}"
        counter += 1

    shutil.copy2(source, destination)
    _reset_index()

    return destination


def resolve_pdf(name):

    pdfs = _pdf_paths()

    if not pdfs:
        raise FileNotFoundError("La biblioteca está vacía.")

    if name.isdigit():

        position = int(name)

        if 1 <= position <= len(pdfs):
            return pdfs[position - 1]

        raise FileNotFoundError(f"Número fuera de rango (1-{len(pdfs)}): {name}")

    lowered = name.lower()

    exact = next((path for path in pdfs if path.name.lower() == lowered), None)

    if exact:
        return exact

    partial = [path for path in pdfs if lowered in path.name.lower()]

    if len(partial) == 1:
        return partial[0]

    if len(partial) > 1:
        raise ValueError("Varios documentos coinciden: " + ", ".join(path.name for path in partial))

    raise FileNotFoundError(f"No encuentro el documento: {name}")


def delete_pdf(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"No existe el documento: {path}")

    path.unlink()
    _reset_index()

    return path


# =====================================
# EXTRACCIÓN DE TEXTO
# =====================================


def _load_pypdf():

    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError(
            "Falta la librería 'pypdf' para leer los PDFs.\n"
            "Instálala con: uv pip install --python audio/.venv312/bin/python pypdf"
        ) from e

    return PdfReader


def _extract_pages(path):

    PdfReader = _load_pypdf()

    try:

        reader = PdfReader(str(path))

        if reader.is_encrypted:

            try:
                reader.decrypt("")
            except Exception:
                raise ValueError(f"El PDF está protegido con contraseña: {path.name}")

        pages = []

        for number, page in enumerate(reader.pages, start=1):

            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""

            if text.strip():
                pages.append((number, text))

        return pages

    except ValueError:
        raise

    except Exception as e:
        raise ValueError(f"No se pudo leer el PDF '{path.name}': {e}") from e


def _make_chunks(pages, document_name):

    chunks = []

    for number, text in pages:

        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            continue

        if len(text) <= MAX_CHUNK_CHARS:
            chunks.append((document_name, number, text))
            continue

        step = MAX_CHUNK_CHARS - CHUNK_OVERLAP
        start = 0

        while start < len(text):

            piece = text[start : start + MAX_CHUNK_CHARS]
            chunks.append((document_name, number, piece))

            if start + MAX_CHUNK_CHARS >= len(text):
                break

            start += step

    return chunks


# =====================================
# GRAFO DE CONOCIMIENTO
# =====================================


def _tokenize(text):

    tokens = re.findall(r"[a-záéíóúüñäöüß0-9]+", text.lower())

    cjk = re.findall(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]", text)

    if len(cjk) == 1:
        tokens.extend(cjk)
    else:
        tokens.extend(a + b for a, b in zip(cjk, cjk[1:]))

    return tokens


def _concepts(text):

    tokens = _tokenize(text)

    words = [
        token
        for token in tokens
        if token not in STOPWORDS and (len(token) >= 3 or not token.isascii())
    ]

    bigrams = [
        left + " " + right
        for left, right in zip(tokens, tokens[1:])
        if left not in STOPWORDS
        and right not in STOPWORDS
        and len(left) >= 3
        and len(right) >= 3
        and left.isascii()
        and right.isascii()
    ]

    return words, bigrams


def _reset_index():

    global graph_nodes, graph_edges, graph_adjacency
    global concept_frequency, graph_chunk_count, graph_signature

    graph_nodes = {}
    graph_edges = {}
    graph_adjacency = {}
    concept_frequency = {}
    graph_chunk_count = 0
    graph_signature = None


def _signature(documents):

    resources = ()

    if STOPWORDS_FILE.exists():

        stat = STOPWORDS_FILE.stat()
        resources = (("stopwords.json", stat.st_size, int(stat.st_mtime)),)

    return resources + tuple(
        (doc["name"], doc["size"], int(doc["modified"].timestamp())) for doc in documents
    )


def _build_graph():

    global graph_nodes, graph_edges, graph_adjacency
    global concept_frequency, graph_chunk_count, graph_signature

    documents = list_pdfs()
    signature = _signature(documents)

    if graph_signature == signature and graph_nodes:
        return

    if _load_graph(signature):
        return

    graph_nodes = {}
    graph_edges = {}
    graph_adjacency = {}
    concept_frequency = {}
    graph_chunk_count = 0

    for doc in documents:

        pages = _extract_pages(doc["path"])

        for document_name, page_number, chunk_text in _make_chunks(pages, doc["name"]):

            chunk_id = f"c{graph_chunk_count}"
            graph_chunk_count += 1

            words, bigrams = _concepts(chunk_text)

            graph_nodes[chunk_id] = {
                "type": "chunk",
                "document": document_name,
                "page": page_number,
                "text": chunk_text,
                "length": max(1, len(words)),
            }

            frequencies = {}

            for concept in words + bigrams:
                frequencies[concept] = frequencies.get(concept, 0) + 1

            for concept, count in frequencies.items():

                concept_id = "t:" + concept

                graph_nodes.setdefault(
                    concept_id,
                    {
                        "type": "concept",
                        "label": concept,
                    },
                )

                graph_edges[(chunk_id, concept_id)] = count
                concept_frequency[concept] = concept_frequency.get(concept, 0) + 1

            # Co-ocurrencia entre los conceptos más importantes del fragmento
            top = sorted(
                frequencies,
                key=lambda concept: frequencies[concept],
                reverse=True,
            )[:40]

            for position, left in enumerate(top):
                for right in top[position + 1 :]:
                    edge = tuple(sorted(("t:" + left, "t:" + right)))
                    graph_edges[edge] = graph_edges.get(edge, 0) + 1

    for (source, target), weight in graph_edges.items():
        graph_adjacency.setdefault(source, {})[target] = weight
        graph_adjacency.setdefault(target, {})[source] = weight

    graph_signature = signature

    if not graph_nodes:
        return

    try:
        _write_graph(GRAPH_FILE)
    except OSError:
        pass


def _graph_payload():

    signature = _signature(list_pdfs())

    nodes = []

    for node_id, node in graph_nodes.items():

        if node["type"] == "chunk":
            nodes.append(
                {
                    "id": node_id,
                    "tipo": "fragmento",
                    "documento": node["document"],
                    "pagina": node["page"],
                    "texto": node["text"],
                    "longitud": node["length"],
                }
            )
        else:
            nodes.append(
                {
                    "id": node_id,
                    "tipo": "concepto",
                    "etiqueta": node["label"],
                }
            )

    edges = [
        {
            "origen": source,
            "destino": target,
            "peso": weight,
            "relacion": (
                "menciona" if source.startswith("c") or target.startswith("c") else "co-ocurrencia"
            ),
        }
        for (source, target), weight in graph_edges.items()
    ]

    return {
        "version": 1,
        "generado": datetime.now().isoformat(timespec="seconds"),
        "firma": [list(item) for item in signature],
        "fragmentos": graph_chunk_count,
        "conceptos": concept_frequency,
        "nodos": nodes,
        "aristas": edges,
    }


def _write_graph(destination):

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(_graph_payload(), ensure_ascii=False),
        encoding="utf-8",
    )

    return destination


def _load_graph(signature):

    global graph_nodes, graph_edges, graph_adjacency
    global concept_frequency, graph_chunk_count, graph_signature

    if not GRAPH_FILE.exists():
        return False

    try:

        data = json.loads(GRAPH_FILE.read_text(encoding="utf-8"))

        stored = tuple(tuple(item) for item in data["firma"])

        if stored != signature:
            return False

        nodes = {}

        for node in data["nodos"]:

            if node["tipo"] == "fragmento":
                nodes[node["id"]] = {
                    "type": "chunk",
                    "document": node["documento"],
                    "page": node["pagina"],
                    "text": node.get("texto", ""),
                    "length": node.get("longitud", 1),
                }
            else:
                nodes[node["id"]] = {
                    "type": "concept",
                    "label": node["etiqueta"],
                }

        edges = {(edge["origen"], edge["destino"]): edge["peso"] for edge in data["aristas"]}

        adjacency = {}

        for (source, target), weight in edges.items():
            adjacency.setdefault(source, {})[target] = weight
            adjacency.setdefault(target, {})[source] = weight

        graph_nodes = nodes
        graph_edges = edges
        graph_adjacency = adjacency
        concept_frequency = data.get("conceptos", {})
        graph_chunk_count = data.get("fragmentos", 0)
        graph_signature = signature

        return True

    except Exception:
        return False


def load_graph():

    _build_graph()

    return {
        "documents": len(list_pdfs()),
        "chunks": graph_chunk_count,
        "concepts": len(concept_frequency),
    }


def clear_graph():

    existed = GRAPH_FILE.exists()

    _reset_index()

    if existed:
        GRAPH_FILE.unlink()

    return existed


def _concept_idf(concept):

    frequency = concept_frequency.get(concept)

    if not frequency or not graph_chunk_count:
        return 0.0

    return log(1 + graph_chunk_count / frequency)


def _match_concepts(token):

    matches = []

    if token in concept_frequency:
        matches.append(token)

    for suffix in ("s", "es"):
        candidate = token + suffix
        if candidate in concept_frequency:
            matches.append(candidate)

    if len(token) >= 4:
        matches.extend(
            concept
            for concept in concept_frequency
            if " " not in concept and len(concept) > len(token) and concept.startswith(token)
        )

    return matches


def _rank(query):

    empty = {"chunks": [], "related": []}

    if not query or not query.strip():
        return empty

    if not _pdf_paths():
        return empty

    _build_graph()

    if not graph_nodes:
        return empty

    tokens = [
        token
        for token in _tokenize(query)
        if token not in STOPWORDS and (len(token) >= 3 or not token.isascii())
    ]

    if not tokens:
        return empty

    seed_scores = {}

    for token in tokens:
        for concept in _match_concepts(token):
            seed_scores[concept] = seed_scores.get(concept, 0.0) + _concept_idf(concept)

    if not seed_scores:
        return empty

    seeds = sorted(
        seed_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:CONCEPT_RESULTS]

    chunk_scores = {}
    related_scores = {}

    for concept, seed in seeds:

        concept_id = "t:" + concept

        for neighbor, weight in graph_adjacency.get(concept_id, {}).items():

            node = graph_nodes[neighbor]

            if node["type"] == "chunk":
                chunk_scores[neighbor] = chunk_scores.get(neighbor, 0.0) + weight * seed
                continue

            neighbor_concept = node["label"]

            related_scores[neighbor_concept] = (
                related_scores.get(neighbor_concept, 0.0) + weight * seed * GRAPH_DAMPING
            )

            neighbor_idf = _concept_idf(neighbor_concept)

            for chunk_id, chunk_weight in graph_adjacency.get(neighbor, {}).items():
                if graph_nodes[chunk_id]["type"] == "chunk":
                    chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + (
                        chunk_weight * neighbor_idf * seed * GRAPH_DAMPING
                    )

    if not chunk_scores:
        return empty

    normalized = {
        chunk_id: score / (graph_nodes[chunk_id]["length"] ** 0.5)
        for chunk_id, score in chunk_scores.items()
    }

    ranked = sorted(normalized.items(), key=lambda item: item[1], reverse=True)

    chunks = []

    for chunk_id, score in ranked[:CONTEXT_RESULTS]:

        node = graph_nodes[chunk_id]
        neighbors = graph_adjacency.get(chunk_id, {})

        concepts = [
            graph_nodes[neighbor]["label"]
            for neighbor in sorted(
                neighbors,
                key=lambda key: neighbors[key],
                reverse=True,
            )
            if graph_nodes[neighbor]["type"] == "concept"
        ][:RELATED_CHUNK_CONCEPTS]

        chunks.append(
            {
                "document": node["document"],
                "page": node["page"],
                "text": node["text"],
                "score": score,
                "concepts": concepts,
            }
        )

    seeds_set = {concept for concept, _ in seeds}

    related = [
        concept
        for concept, _ in sorted(
            related_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        if concept not in seeds_set
    ][:RELATED_RESULTS]

    return {"chunks": chunks, "related": related}


def search(query, limit=CONTEXT_RESULTS):

    return _rank(query)["chunks"][:limit]


# =====================================
# CONTEXTO PARA EL PROFESOR
# =====================================


def build_context(query, model=None):

    if not is_enabled():
        return None

    ranked = _rank(query)

    if not ranked["chunks"]:
        return None

    blocks = []
    used = 0

    for item in ranked["chunks"]:

        block = f"[{item['document']} — página {item['page']}]\n{item['text']}"

        if blocks and used + len(block) > CONTEXT_MAX_CHARS:
            break

        blocks.append(block)
        used += len(block)

    if not blocks:
        return None

    header = get_prompt(model, "contexto_biblioteca", CONTEXT_HEADER)

    if ranked["related"]:
        label = get_prompt(model, "relacionados", RELATED_LABEL)
        header += "\n" + label + ", ".join(ranked["related"])

    return header + "\n\n" + "\n\n".join(blocks)


# =====================================
# GRAFO: RESUMEN Y EXPORTACIÓN
# =====================================


def graph_summary():

    _build_graph()

    chunks = sum(1 for node in graph_nodes.values() if node["type"] == "chunk")
    concepts = sum(1 for node in graph_nodes.values() if node["type"] == "concept")

    top_concepts = sorted(
        concept_frequency.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:10]

    bridges = [
        (graph_nodes[source]["label"], graph_nodes[target]["label"], weight)
        for (source, target), weight in sorted(
            graph_edges.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        if source.startswith("t:") and target.startswith("t:")
    ][:10]

    return {
        "documents": len(list_pdfs()),
        "chunks": chunks,
        "concepts": concepts,
        "edges": len(graph_edges),
        "top_concepts": top_concepts,
        "bridges": bridges,
    }


def export_graph(path=None):

    _build_graph()

    return _write_graph(Path(path) if path else GRAPH_FILE)


# =====================================
# INTERFAZ DE LÍNEA DE COMANDOS
# =====================================


def print_usage():

    print("\nUso: python conocimiento.py <comando> [argumentos]")
    print("\nComandos:")
    print("  listar                  Muestra los documentos de la biblioteca")
    print("  agregar <ruta>...       Añade uno o varios PDFs a la biblioteca")
    print("  quitar <n|nombre>       Elimina un documento de la biblioteca")
    print("  buscar <consulta>       Prueba la búsqueda sobre los PDFs")
    print("  grafo [borrar]          Muestra/exporta el grafo; «grafo borrar» lo elimina")


def main():

    arguments = sys.argv[1:]

    if not arguments:
        print_usage()
        return

    command = arguments[0].lower()

    try:

        if command == "listar":

            documents = list_pdfs()

            if not documents:
                print("\nLa biblioteca está vacía.")
                print(f"Carpeta de la biblioteca: {KNOWLEDGE_DIR}")
                return

            print(f"\n📚 Biblioteca ({len(documents)} documentos):")

            for number, doc in enumerate(documents, start=1):
                size_kb = doc["size"] / 1024
                modified = doc["modified"].strftime("%d/%m/%Y %H:%M")
                print(f"{number}. {doc['name']} · {size_kb:.0f} KB · {modified}")

        elif command == "agregar":

            if len(arguments) < 2:
                print("\nUso: python conocimiento.py agregar /ruta/archivo.pdf [más...]")
                return

            for route in arguments[1:]:
                saved = add_pdf(route)
                print("Documento añadido:", saved.name)

        elif command == "quitar":

            if len(arguments) < 2:
                print("\nUso: python conocimiento.py quitar <número o nombre>")
                return

            target = resolve_pdf(arguments[1])

            answer = input(f"¿Quitar '{target.name}'? (s/n): ").strip().lower()

            if answer in ("s", "si", "sí"):
                delete_pdf(target)
                print("Documento eliminado.")
            else:
                print("Operación cancelada.")

        elif command == "buscar":

            query = " ".join(arguments[1:]).strip()

            if not query:
                print("\nUso: python conocimiento.py buscar <consulta>")
                return

            results = search(query)

            if not results:
                print("\nSin resultados en la biblioteca.")
                return

            for item in results:
                print(
                    f"\n[{item['document']} — página {item['page']}]"
                    f" (relevancia {item['score']:.2f})"
                )
                print(item["text"][:400] + ("…" if len(item["text"]) > 400 else ""))

        elif command == "grafo":

            if len(arguments) > 1 and arguments[1].strip().lower() in (
                "borrar",
                "limpiar",
                "reset",
            ):

                deleted = clear_graph()

                if deleted:
                    print("\nGrafo borrado. Se reconstruirá en la próxima consulta.")
                else:
                    print("\nNo había ningún grafo guardado.")

                return

            summary = graph_summary()

            if not summary["chunks"]:
                print("\nLa biblioteca está vacía.")
                print(f"Carpeta de la biblioteca: {KNOWLEDGE_DIR}")
                return

            print("\n🧠 Grafo de conocimiento:")
            print("Documentos:", summary["documents"])
            print("Fragmentos:", summary["chunks"])
            print("Conceptos:", summary["concepts"])
            print("Conexiones:", summary["edges"])

            print("\nConceptos principales:")

            for concept, frequency in summary["top_concepts"]:
                print(f"  · {concept} ({frequency})")

            print("\nConexiones más fuertes:")

            for left, right, weight in summary["bridges"]:
                print(f"  · {left} ↔ {right} ({weight})")

            exported = export_graph()
            print("\nGrafo exportado en:", exported)

        else:
            print("\nComando no válido:", command)
            print_usage()

    except (ValueError, FileNotFoundError, ImportError) as e:
        print("\nError:", e)

    except Exception as e:
        print("\nError inesperado:", e)


if __name__ == "__main__":
    main()
