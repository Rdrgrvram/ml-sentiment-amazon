# Presentación de defensa en 10 diapositivas

Duración objetivo: 10 a 12 minutos. Las cifras deben copiarse de `reports/` después de ejecutar
`python -m src.validate_project`.

1. **Problema y objetivo, 50 segundos.** Clasificar sentimiento en reseñas de electrónica y explorar temas.
2. **Dataset y fuente, 55 segundos.** Amazon Reviews 2023 Electronics, McAuley Lab, acceso 16/10/2026,
   muestra balanceada de 49 998 reseñas.
3. **EDA y calidad, 65 segundos.** Desbalance original, etiqueta débil, longitud y ausencia de faltantes o
   duplicados en el subconjunto.
4. **Preparación y validación, 65 segundos.** Limpieza, TF-IDF, partición 64/16/20 y prevención de leakage.
5. **Baseline y modelos, 60 segundos.** Dummy, LogReg, SVM lineal y LightGBM bajo el mismo protocolo.
6. **Resultados supervisados, 65 segundos.** Tabla comparativa y elección de LogReg C=1 por validación.
7. **Errores y limitaciones, 65 segundos.** Confusión de neutro, textos cortos y desacuerdo texto-estrellas.
8. **No supervisado, 85 segundos.** UMAP–HDBSCAN final, cobertura, ruido, temas y comparación con benchmarks.
9. **AutoML, 65 segundos.** Configuración, resultado frente al modelo manual y trade-offs.
10. **Conclusiones del EC2, 55 segundos.** Evidencia principal y limitaciones de la Parte I.

Después de la diapositiva 22 del PPTX original, pasar a las diapositivas nuevas del archivo
`reports/Sentimiento_resenas_presentacion_Parte_I_y_II.pptx` (se agregaron al final, antes de “Gracias”).
La diapositiva 2 y la 22 del deck original describen la Parte II como trabajo futuro: en la defensa hay que
decir que eso era el alcance del EC2 y que la Parte II ya está ejecutada.

## Parte II, unos 3 minutos

1. **Qué se agregó, 40 segundos.** Misma muestra, misma partición y la misma limpieza de títulos `Five Stars`.
   DistilBERT para clasificar, MiniLM + FAISS para buscar por significado, y una demo en Streamlit que
   registra latencia y confianza sin guardar el texto de la consulta.
2. **Resultado, 50 segundos.** DistilBERT: F1 macro de validación **0,779** y de test **0,781** (accuracy
   **0,780**). LogReg del EC2: **0,741** y **0,748**. Mejora de test **+0,033**. Errores en test: 2.200
   frente a 2.523. Neutro sigue siendo la clase difícil (F1 **0,686** frente a **0,653**).
3. **Dónde se equivoca, 40 segundos.** Casi no confunde positivo con negativo (74 casos). El límite está en
   neutro contra negativo (1.439) y neutro contra positivo (687): opiniones mixtas y ruido de las estrellas.
4. **Búsqueda, 40 segundos.** En 12 consultas, primera anotación de una persona: MiniLM + FAISS nDCG@5
   **0,978** frente a TF-IDF **0,803**. Decir explícitamente que falta la segunda revisión; no afirmar
   acuerdo entre anotadores.

No mencionar RoBERTa como modelo evaluado: el entrenamiento se cortó por memoria y no hay métrica final.

## Reparto sugerido

- Mauricio: diapositivas 1 a 4.
- Rodrigo: diapositivas 5, 6 y 9.
- Laura: diapositivas 7 y 8.
- Mayte: diapositiva 10, control del tiempo y transiciones.

Todos deben estudiar `guia_preguntas.md`: el docente puede dirigir cualquier pregunta a cualquier integrante.
