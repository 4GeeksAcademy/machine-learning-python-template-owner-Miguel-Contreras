"""Reusable RAG assistant for the Colmena Coworking documents."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import requests
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter


ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "data" / "raw" / "docs"
MODELS_DIR = ROOT_DIR / "models"
EMBEDDINGS_PATH = MODELS_DIR / "embeddings.npy"
CHUNKS_PATH = MODELS_DIR / "chunks.json"
UMBRAL_OPTIMO = 0.3459
ABSTENCION = "No encuentro información suficiente en la documentación disponible para responder a esa pregunta."

load_dotenv(ROOT_DIR / ".env")
LLM_API_URL = os.getenv("LLM_API_URL")
LLM_API_KEY = os.getenv("LLM_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
LLM_MODEL = os.getenv("LLM_MODEL")

chunks: list[dict[str, Any]] = []
matriz_embeddings = np.empty((0, 0), dtype=np.float64)


def _require_api_settings() -> None:
    if not all((LLM_API_URL, LLM_API_KEY, EMBEDDING_MODEL, LLM_MODEL)):
        raise RuntimeError("Faltan LLM_API_URL, LLM_API_KEY, EMBEDDING_MODEL o LLM_MODEL en .env.")


def _endpoint_v1(route: str) -> str:
    if not LLM_API_URL:
        raise RuntimeError("Falta LLM_API_URL en .env.")
    base = LLM_API_URL.rstrip("/")
    return f"{base}/{route}" if base.endswith("/v1") else f"{base}/v1/{route}"


def obtener_embeddings(textos: list[str]) -> np.ndarray:
    """Return one embedding row per input text, ordered by response index."""
    _require_api_settings()
    if not isinstance(textos, list) or not textos or any(
        not isinstance(texto, str) or not texto.strip() for texto in textos
    ):
        raise ValueError("textos debe ser una lista no vacía de cadenas no vacías.")

    for intento in range(3):
        response = requests.post(
            _endpoint_v1("embeddings"),
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            json={"model": EMBEDDING_MODEL, "input": textos},
            timeout=60,
        )
        if response.status_code == 429 and intento < 2:
            continue
        break
    if not response.ok:
        raise RuntimeError(f"Error HTTP al obtener embeddings ({response.status_code}): {response.text[:500]}")
    try:
        datos = sorted(response.json()["data"], key=lambda item: item["index"])
        matriz = np.asarray([item["embedding"] for item in datos], dtype=np.float64)
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise RuntimeError("La respuesta de embeddings no tiene el formato esperado.") from error
    if matriz.ndim != 2 or matriz.shape[0] != len(textos) or matriz.shape[1] == 0:
        raise RuntimeError("Los embeddings recibidos no forman una matriz numérica válida.")
    if not np.all(np.isfinite(matriz)):
        raise RuntimeError("Los embeddings recibidos contienen valores no finitos.")
    return matriz


def obtener_embedding(texto: str) -> np.ndarray:
    return obtener_embeddings([texto])[0]


def _payload_chunk(contenido: str, archivo: str, documento: str, seccion: str) -> dict[str, Any]:
    return {
        "texto": f"{documento} - {seccion}\n{contenido.strip()}",
        "metadatos": {
            "archivo": archivo,
            "documento": documento,
            "seccion": seccion,
            "sede": "Lisboa" if archivo == "lisbon_house_rules.md" else "Madrid/Barcelona",
            "idioma": "en" if archivo == "lisbon_house_rules.md" else "es",
        },
    }


def _construir_chunks(directorio_documentos: Path = DOCS_DIR) -> list[dict[str, Any]]:
    archivos = sorted(directorio_documentos.glob("*.md"))
    if not archivos:
        raise FileNotFoundError(f"No hay archivos .md en {directorio_documentos}.")
    splitter_markdown = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "documento"), ("##", "seccion")],
        strip_headers=True,
    )
    splitter_aviso = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=50)
    resultado: list[dict[str, Any]] = []
    for ruta in archivos:
        archivo = ruta.name
        texto = ruta.read_text(encoding="utf-8")
        documento = next(
            (line[2:].strip() for line in texto.splitlines() if line.startswith("# ")),
            ruta.stem.replace("_", " ").title(),
        )
        if archivo == "aviso-verano.md":
            partes = splitter_aviso.create_documents(
                [texto],
                metadatas=[{
                    "documento": "Aviso de verano",
                    "seccion": "Cambios de horario y servicios en verano",
                }],
            )
        else:
            partes = splitter_markdown.split_text(texto)
        resultado.extend(
            _payload_chunk(
                parte.page_content,
                archivo,
                parte.metadata.get("documento", documento),
                parte.metadata.get("seccion", "General"),
            )
            for parte in partes
        )
    return resultado


def _guardar_indice(chunks_a_guardar: list[dict[str, Any]], embeddings: np.ndarray, directorio_models: Path) -> None:
    directorio_models.mkdir(parents=True, exist_ok=True)
    np.save(directorio_models / "embeddings.npy", embeddings)
    with (directorio_models / "chunks.json").open("w", encoding="utf-8") as archivo:
        json.dump(chunks_a_guardar, archivo, ensure_ascii=False, indent=2)


def construir_indice() -> tuple[list[dict[str, Any]], np.ndarray]:
    """Build the document index, persist it, and make it the active index."""
    global chunks, matriz_embeddings
    _require_api_settings()
    chunks = _construir_chunks()
    matriz_embeddings = obtener_embeddings([chunk["texto"] for chunk in chunks])
    _guardar_indice(chunks, matriz_embeddings, MODELS_DIR)
    return chunks, matriz_embeddings


def cargar_indice(directorio_models: str | Path = MODELS_DIR) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Load and activate a persisted index."""
    global chunks, matriz_embeddings
    directorio = Path(directorio_models)
    embeddings_path = directorio / "embeddings.npy"
    chunks_path = directorio / "chunks.json"
    if not embeddings_path.is_file() or not chunks_path.is_file():
        raise FileNotFoundError(f"Faltan archivos del índice en {directorio}.")
    matriz_embeddings = np.load(embeddings_path)
    with chunks_path.open(encoding="utf-8") as archivo:
        chunks = json.load(archivo)
    if matriz_embeddings.ndim != 2 or matriz_embeddings.shape[0] != len(chunks):
        raise ValueError("La matriz de embeddings y los chunks no tienen dimensiones compatibles.")
    return chunks, matriz_embeddings


def inicializar_rag(forzar_reconstruccion: bool = False) -> tuple[list[dict[str, Any]], np.ndarray]:
    if not forzar_reconstruccion and EMBEDDINGS_PATH.is_file() and CHUNKS_PATH.is_file():
        return cargar_indice(MODELS_DIR)
    return construir_indice()


def buscar(
    pregunta: str,
    k: int = 3,
    sede: str | None = None,
    idioma: str | None = None,
    umbral_minimo: float | None = None,
) -> list[dict[str, Any]]:
    if k < 1:
        raise ValueError("k debe ser positivo.")
    if not chunks or matriz_embeddings.size == 0:
        raise RuntimeError("El índice no está inicializado. Ejecuta inicializar_rag().")
    indices = [
        indice
        for indice, chunk in enumerate(chunks)
        if (sede is None or chunk["metadatos"]["sede"] == sede)
        and (idioma is None or chunk["metadatos"]["idioma"] == idioma)
    ]
    if not indices:
        return []
    consulta = obtener_embedding(pregunta)
    vectores = matriz_embeddings[indices]
    scores = (vectores @ consulta) / (np.linalg.norm(vectores, axis=1) * np.linalg.norm(consulta))
    resultados = []
    for indice, score in sorted(zip(indices, scores), key=lambda par: par[1], reverse=True):
        if umbral_minimo is not None and score < umbral_minimo:
            continue
        resultados.append({"score": float(score), "texto": chunks[indice]["texto"], **chunks[indice]["metadatos"]})
        if len(resultados) == k:
            break
    return resultados


def responder(
    pregunta: str,
    k: int = 3,
    sede: str | None = None,
    idioma: str | None = None,
    umbral: float = UMBRAL_OPTIMO,
) -> dict[str, Any]:
    resultados = buscar(pregunta, k=k, sede=sede, idioma=idioma, umbral_minimo=umbral)
    if not resultados:
        return {"pregunta": pregunta, "respuesta": ABSTENCION, "fuentes": [], "uso_llm": False}
    _require_api_settings()
    contexto = "\n\n".join(
        f"[Fragmento {indice}] {resultado['documento']} - {resultado['seccion']}\n{resultado['texto']}"
        for indice, resultado in enumerate(resultados, start=1)
    )
    system_prompt = (
        "Eres un asistente de Colmena Coworking. Responde únicamente usando los fragmentos de contexto proporcionados. "
        "Si el contexto no contiene la respuesta exacta, di que no tienes esa información; no inventes ni asumas datos externos. "
        "Responde en el mismo idioma de la pregunta. Al final incluye siempre las citas exactas con el formato "
        "Fuentes: [documento - sección]."
    )
    response = requests.post(
        _endpoint_v1("chat/completions"),
        headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": LLM_MODEL,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Pregunta:\n{pregunta}\n\nContexto:\n{contexto}"},
            ],
        },
        timeout=60,
    )
    if not response.ok:
        raise RuntimeError(f"Error HTTP al generar la respuesta ({response.status_code}): {response.text[:500]}")
    try:
        respuesta = response.json()["choices"][0]["message"]["content"].strip()
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        raise RuntimeError("La respuesta del LLM no tiene el formato esperado.") from error
    if not respuesta:
        raise RuntimeError("El LLM devolvió una respuesta vacía.")
    fuentes = [{key: resultado[key] for key in ("documento", "seccion", "archivo", "score")} for resultado in resultados]
    return {"pregunta": pregunta, "respuesta": respuesta, "fuentes": fuentes, "uso_llm": True}


if __name__ == "__main__":
    inicializar_rag()
    print(responder("Soy de la sede de Madrid, ¿puedo traer a mi perro?", sede="Madrid/Barcelona"))
    print(responder("¿Puedo alquilar una taquilla para guardar el casco de mi moto?"))
