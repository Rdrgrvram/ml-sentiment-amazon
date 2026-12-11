# Guía breve para las preguntas de defensa

1. **¿Por qué se puede resolver con ML?** Hay texto histórico con una señal de etiqueta derivada del rating y
   patrones léxicos que permiten aprender una función de clasificación.
2. **¿Qué hallazgo del EDA fue más importante?** El desbalance original y la ambigüedad de tres estrellas;
   motivaron el muestreo balanceado, F1 macro y el seguimiento de F1 neutro.
3. **¿Cómo evitaron leakage?** Separación fija 64/16/20; transformadores ajustados solo con entrenamiento;
   test aislado; exclusión de rating y eliminación de títulos `Five Stars`.
4. **¿Por qué F1 macro?** Da el mismo peso a negativo, neutro y positivo, independientemente de frecuencia.
5. **¿Cuál fue el baseline?** Dummy de clase más frecuente, F1 macro 0,167; establece el piso sin aprender texto.
6. **¿Qué modelo generalizó mejor?** TF-IDF + LogReg C=1, elegido por F1 de validación 0,741; en test 0,748.
7. **¿Qué errores persisten?** Principalmente neutro↔negativo y neutro↔positivo por opiniones mixtas,
   textos cortos y desacuerdo entre texto y estrellas.
8. **¿Qué significan los clusters?** Son patrones exploratorios de vocabulario y temas; no son categorías
   reales ni clases de sentimiento. El 24,5 % de ruido representa casos sin pertenencia densa clara.
9. **¿Qué encontró AutoML?** Favoreció nuevamente una familia lineal; se compara con el modelo manual bajo
   el mismo holdout y muestra el costo de automatización frente a control e interpretabilidad.
10. **¿Qué cambió en la Parte II?** Se mantuvieron la partición y la limpieza del EC2. Se afinó
    DistilBERT (F1 macro de validación 0,779 y de test 0,781), se indexaron las 49.998 reseñas con MiniLM +
    FAISS y se integró una demo con monitoreo operativo. La recuperación es una primera anotación de 12
    consultas; todavía no hay segundo anotador.
11. **¿Por qué DistilBERT mejora a LogReg?** Porque el significado de una palabra depende del contexto. En
    test sube de 0,748 a 0,781 y baja de 2.523 a 2.200 errores. LogReg igual acierta 663 casos donde
    DistilBERT falla: no es que el modelo clásico haya quedado inútil.
12. **¿Por qué el neutro sigue fallando?** De 2.200 errores, 1.439 son negativo↔neutro y 687 positivo↔neutro.
    Positivo↔negativo son solo 74. El techo está en reseñas de 3 estrellas con opiniones mixtas, no en
    confundir una reseña claramente buena con una claramente mala.
13. **¿Por qué 256 tokens?** El 93,9 % de las reseñas de test cabe en 256 tokens. El resto ya mezcla elogio
    y queja; alargar el contexto no mueve el resultado de forma importante.
14. **¿Probaron un modelo más grande?** Se dejó configurado `roberta-base` en una carpeta aparte para no
    pisar DistilBERT. El entrenamiento no terminó porque la GPU del Mac se quedó sin memoria. No hay F1 de
    RoBERTa y no se presenta como resultado.
15. **¿La app guarda las reseñas que escribe el usuario?** No. Guarda modelo, clase predicha, confianza,
    longitud, latencia y similitud de la búsqueda.
