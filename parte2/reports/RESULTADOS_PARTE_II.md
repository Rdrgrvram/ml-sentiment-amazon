# Resultados experimentales — Parte II

## Recuperación semántica

Se compararon TF-IDF y `all-MiniLM-L6-v2` + FAISS sobre 12 consultas y cinco resultados por consulta.
La primera anotación usa la escala 0 (irrelevante), 1 (parcial) y 2 (relevante). Debe ser revisada por al
menos un segundo integrante antes de afirmar acuerdo entre anotadores.

| Método | Precision@5 | MRR | nDCG@5 | MAP@5 |
|---|---:|---:|---:|---:|
| MiniLM + FAISS | **0,9667** | **1,0000** | **0,9784** | **0,9906** |
| TF-IDF | 0,8000 | 0,9167 | 0,8033 | 0,8758 |

Lectura: MiniLM recuperó resultados relevantes con mayor consistencia y ordenó mejor los resultados con
distintos grados de relevancia. La evaluación es pequeña y depende de juicio humano; no representa todas las
consultas posibles. Gráfica en `parte2/reports/figures/comparativa_recuperacion.png`.

## Clasificación

El entrenamiento final de DistilBERT (`distilbert-base-uncased`) se ejecutó aplicando la misma limpieza de
títulos automáticos de estrellas que la Parte I (`strip_star_titles: true` en `parte2/config/part2.yaml`,
eliminando prefijos como `Five Stars` o `One Star` presentes en el 6,92 % de las reseñas). Se entrenaron dos
épocas en Apple Silicon (MPS) durante 1.237,6 segundos sobre 31.998 reseñas de entrenamiento, 8.000 de
validación y 10.000 de test. El test se consultó una sola vez después de seleccionar el mejor checkpoint por
F1 macro de validación (época 2).

| Modelo (misma partición y sin títulos de estrellas) | F1 validación | Accuracy test | F1 macro test | Observación |
|---|---:|---:|---:|---|
| Regresión Logística EC2 | 0,741 | 0,748 | 0,748 | Baseline clásico seleccionado por validación |
| DistilBERT | **0,779** | **0,780** | **0,781** | Mejor checkpoint seleccionado en validación (época 2) |

Desempeño de DistilBERT por clase en test (`10.000` reseñas):

| Clase | Precision | Recall | F1 | Soporte |
|---|---:|---:|---:|---:|
| Negativo | 0,774 | 0,771 | 0,773 | 3.333 |
| Neutro | 0,675 | 0,698 | 0,686 | 3.333 |
| Positivo | 0,897 | 0,872 | 0,884 | 3.334 |

Lectura comparativa (`parte2/reports/comparativa_errores_modelos.json`):
- DistilBERT mejora el F1 macro de test en **+0,0327 puntos** respecto a Regresión Logística (`0,7810` frente
  a `0,7483`, con una ganancia de `+0,033` en F1 neutro: `0,686` frente a `0,653`) y reduce los errores en test
  de `2.523` a `2.200`.
- Ambos modelos coinciden en el `82,29 %` del test (`6.814` aciertos compartidos y `1.537` errores
  compartidos); DistilBERT corrige `986` errores de LogReg mientras LogReg acierta `663` casos donde falla
  DistilBERT.

Evidencias generadas:
- `parte2/reports/transformer_metrics.json`
- `parte2/reports/comparativa_errores_modelos.json`
- `parte2/reports/errores_distilbert.csv`
- `parte2/reports/discrepancias_modelos.csv`
- `parte2/reports/figures/transformer_confusion.png`
- `parte2/reports/figures/comparativa_clasificacion.png`
- `parte2/reports/figures/comparativa_recuperacion.png`

El smoke test de DistilBERT (`parte2/reports/smoke_transformer_metrics.json`) no se incluye como resultado
porque utilizó un subconjunto reducido únicamente para verificar el pipeline.

## Qué se presenta y qué no

El modelo de Deep Learning que se defiende es DistilBERT. Se intentó un segundo entrenamiento aislado con
`roberta-base` (`parte2/config/roberta.yaml`, misma partición, misma limpieza y lote efectivo de 32). No
terminó: en Apple Silicon la memoria de la GPU se agotó antes de completar las dos épocas. No hay F1 de
validación ni de test para RoBERTa, y esa corrida no se reporta como resultado.

`max_length` se dejó en 256 tokens. En las 10.000 reseñas de test, el 93,9 % cabe completo en ese límite
(608 reseñas lo superan). Subirlo a 512 no cambia el grueso de los errores, que están en reseñas que ya
caben y, sobre todo, en la confusión con la clase neutra.
