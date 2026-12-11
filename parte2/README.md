# Parte II — sistema integrado de análisis de reseñas

Esta etapa extiende el EC2 con cuatro componentes: clasificación con Deep Learning, recuperación semántica,
MLOps reproducible y una demo integrada. El test de EC2 se conserva aislado y se usa una sola vez al final.

## Arquitectura

```text
Reseña nueva ──> LogReg / DistilBERT ──> sentimiento + confianza
Consulta ──> MiniLM (384d) ──> FAISS ──> top-k reseñas ──> filtro por sentimiento/rating
                                     └──> evaluación TF-IDF vs semántica
Inferencias ──> JSONL sin texto completo ──> panel de monitoreo y alertas
Experimentos ──> MLflow local + manifiestos versionados
```

## Instalación

```bash
cd /ruta/al/ml-sentiment-amazon
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r parte2/requirements.txt
```

Para entrenar DistilBERT se recomienda Google Colab con GPU. La descarga inicial de los modelos requiere internet.

## 1. Pruebas rápidas

```bash
pytest -q parte2/tests                    # o python -m pytest -q parte2/tests
python -m parte2.src.train_transformer --quick
python -m parte2.src.build_retrieval --limit 300
```

Los modos `--quick` y `--limit` solo verifican el pipeline; sus resultados no se reportan como métricas finales.
Sus artefactos se identifican mediante `quick_mode` y se guardan en rutas separadas del modelo final.

## 2. Modelo de Deep Learning

```bash
python -m parte2.src.train_transformer
python -m parte2.src.evaluate_part2
```

El script `train_transformer` afina `distilbert-base-uncased` sobre texto limpio sin títulos automáticos de estrellas (`strip_star_titles: true`, igual que la Parte I), selecciona el checkpoint por F1 macro de validación, guarda el modelo en `parte2/models/transformer/` y evalúa test una sola vez. `evaluate_part2` genera la matriz de confusión, los errores de test y las gráficas comparativas en `parte2/reports/figures/`. Las métricas se guardan en `parte2/reports/transformer_metrics.json` y, si MLflow está disponible, en `parte2/mlruns/`.

Resultado de la corrida completa sin títulos de estrellas (31.998/8.000/10.000 reseñas, dos épocas, 1.237,6 s
en MPS): F1 macro de validación **0,779** y F1 macro de test **0,781** (accuracy **0,780**). El F1 por clase
en test fue **0,773** negativo, **0,686** neutro y **0,884** positivo.

## 3. Índice semántico

```bash
python -m parte2.src.build_retrieval
```

Genera embeddings normalizados con `all-MiniLM-L6-v2`, un índice FAISS `IndexFlatIP`, metadatos alineados y
un manifiesto con modelo, dimensiones, hash del dataset y tiempo de construcción.

## 4. Evaluación de recuperación

```bash
python -m parte2.src.evaluate_retrieval generate --k 5
```

Abrir `parte2/evaluation/relevance_judgments.csv` y completar `relevance`:

- `0`: no relevante.
- `1`: parcialmente relevante.
- `2`: relevante.

Idealmente dos integrantes deben juzgar los resultados y resolver desacuerdos. Después:

```bash
python -m parte2.src.evaluate_retrieval score
```

Se incluye `first_pass_labels.yaml` como una primera anotación transparente y revisable. Para aplicarla:

```bash
python -m parte2.src.evaluate_retrieval apply-labels
python -m parte2.src.evaluate_retrieval score
```

No debe presentarse como acuerdo entre anotadores hasta que al menos otro integrante la revise.

Se reportan Precision@k, MRR, MAP@k y nDCG@k para TF-IDF y MiniLM + FAISS.

Primera anotación obtenida (pendiente de revisión por un segundo integrante):

| Método | Precision@5 | MRR | nDCG@5 | MAP@5 |
|---|---:|---:|---:|---:|
| MiniLM + FAISS | **0,9667** | **1,0000** | **0,9784** | **0,9906** |
| TF-IDF | 0,8000 | 0,9167 | 0,8033 | 0,8758 |

## 5. Demo

```bash
streamlit run parte2/app/streamlit_app.py
```

La aplicación contiene clasificación, búsqueda semántica con filtros, comparación experimental y monitoreo.
El modelo DistilBERT final ya fue entrenado localmente; si sus artefactos no se copian a otra máquina, la
clasificación clásica sigue funcionando y la interfaz explica cómo volver a entrenarlo.

## Monitoreo y actualización

La demo registra solo métricas operativas: modelo, clase, confianza, longitud, latencia, similitud y cantidad de
resultados. No guarda el texto completo del usuario. Se generan alertas si aumenta la baja confianza o la latencia.

Política propuesta: revisar métricas mensualmente y ejemplos de baja confianza; reentrenar cuando haya nuevos
ejemplos revisados, degradación en una muestra etiquetada o cambio significativo de distribución. Un modelo
candidato solo reemplaza al vigente si supera validación y pasa las pruebas de regresión.

## Limitaciones

- Las etiquetas siguen siendo débiles porque provienen de estrellas.
- MiniLM y DistilBERT están orientados principalmente a inglés.
- La relevancia del buscador requiere juicio humano.
- FAISS `IndexFlatIP` es exacto y adecuado para 50k; para millones conviene un índice aproximado.
- La demo es local y no sustituye una plataforma productiva con autenticación y almacenamiento administrado.
