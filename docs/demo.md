# Memoria técnica — ML-PUD: detección de URL de phishing

## 1. Objetivo y alcance

El proyecto compara enfoques de detección de phishing a partir de la URL, sin acceder a páginas potencialmente maliciosas. El propósito es evaluar no solo el rendimiento predictivo sino también la independencia de los datos, el cambio de distribución, la generalización entre dominios y fuentes, el coste computacional y la reproducibilidad. Se amplía la demo original con ML clásico, aprendizaje profundo, NLP, Transformers preentrenados, modelos causales con LoRA y recuperación de ejemplos de entrenamiento.

Esta memoria documenta la implementación entregada, el protocolo experimental y cómo producir las evidencias. No atribuye resultados reales a datasets que no están disponibles en el archivo de entrada. La evidencia incluida corresponde únicamente a una prueba sintética controlada.

## 2. Datos y estandarización

Se admiten Hannousse, PhiUSIIL, LegitPhish, CompPhish y PhreshPhish. `configs/datasets.json` registra rutas y polaridad de etiquetas. La clase positiva es 1 (phishing). La clase negativa es 0 (legítima). Se reutilizan las particiones estandarizadas Parquet originales o CSV, o se procesa la materia prima local. `scripts/prepare_data.py` genera el CSV canónico, comprueba los identificadores, registra fechas y hostnames, y exporta la auditoría bajo `results/audit/`. Los ficheros de entrada y salida se identifican con SHA-256. No se presupone que los tamaños publicados coincidan con los datos que haya descargado el usuario.

Se normalizan hostnames, dominios y URLs con una Public Suffix List offline; la representación original se conserva. La normalización es una equivalencia de cadenas definida por el proyecto, no una emulación completa de un navegador. Se estudian tres perfiles: `raw` conserva duplicados y conflictos; `conflict_free` elimina URLs con etiquetas contradictorias; `deduplicated` elimina también duplicados. En protocolos temporales y externos, la limpieza se limita al entrenamiento (o conjunto de desarrollo aplicable) para evitar utilizar etiquetas futuras o externas. Las clases y los conjuntos de evaluación pueden variar entre políticas, por lo que las comparaciones de limpieza son descriptivas salvo que se construya un test común.

## 3. Ingeniería de características

El extractor URL-v1 dispone de 38 características manuales: longitud (6), estructura (10), estadísticas (4), tokens (4), palabras indicadoras (2) y caracteres/delimitadores (12). El listado exacto reside en `src/phishing/features.py` y `feature_groups.py`. Se usa un cache local float32 indexado por identificador de muestra y huella de entrada/extractor, evitando recalcular cada característica durante los ajustes internos. Los textos se vectorizan dentro de los pipelines para evitar aprender vocabulario o IDF del test.

Se realizan F00–F26: grupos individuales, eliminación de grupos, varianza, ANOVA, mutual information, chi-cuadrado, correlación, RFE, selección secuencial, L1, árboles, PCA, SVD y LDA. Los tamaños 5/10/15/20/25/30 se prueban cuando corresponda. Los selectores se ajustan en entrenamiento. F19/F20 requieren CV interna compatible y no se combinan con búsqueda anidada mientras no se implemente la reconstrucción de sus índices por fold.

R01–R20 incluyen URL-v1, recuento y presencia binaria de caracteres, unigramas, bigramas, trigramas, TF-IDF de caracteres y tokens, Hashing, SVD e híbridos. Se experimenta con vocabularios 1.000–50.000, Hashing 1.024–65.536 y proyecciones 32–256. La dimensión efectiva puede ser inferior al límite solicitado. Los modelos densos disponen de una barrera de conversión de matrices dispersas de 512 MiB; no es un límite global de memoria.

## 4. Diseño experimental de particiones

Los identificadores canónicos corresponden a `configs/experiments.json`. Se distinguen S01 random, S02 stratified, S03 URL group, S04 hostname group, S05 domain group, S06 stratified domain group, S07 K-fold, S08 stratified K-fold, S09 group K-fold, S10 stratified group K-fold, S11 repeated stratified, S12 repeated group, S13 temporal, S14 rolling temporal, S15 temporal domain, S16 oficial, S17 cross-dataset y S18 LODO. La división de referencia es 70/15/15; el modo full incorpora 50/25/25, 60/20/20, 80/10/10 y 90/5/5, así como 3/5/10 folds y semillas 42/123/2026. La agrupación puede alterar las proporciones reales. Se comprueba que las clases estén presentes y que las muestras no aparezcan simultáneamente en varias particiones. La independencia por dominio solo se exige en protocolos que la prometen. Se registra la huella de cada partición y los solapamientos de URL, hostname y dominio. Los splits temporales requieren cobertura de fechas suficiente y respetan un intervalo de separación configurable de siete días por defecto.

La partición oficial de PhreshPhish se excluye del entrenamiento. S16 utiliza su test original estandarizado; los perfiles limpios modifican el entrenamiento, no el test. S17 evalúa fuentes dirigidas, S18 retiene una fuente completa. Las variantes externas permiten purgar dominios compartidos. El modo `--reserve-final` reserva además el test oficial de cualquier evaluación de desarrollo y elimina dominios/URLs coincidentes de todo el desarrollo.

## 5. Modelos

El catálogo conserva el significado original de M00–M15 y agrega M16–M19 para cubrir modelos presentes en la segunda implementación del archivo. M00 Dummy, M01 Logistic Regression, M02 Gaussian NB, M03 Bernoulli NB, M04 Decision Tree, M05 Random Forest, M06 Extra Trees, M07 KNN, M08 Linear SVM, M09 RBF SVM, M10 SGD, M11 AdaBoost, M12 Histogram Gradient Boosting, M13 XGBoost, M14 LightGBM, M15 CatBoost, M16 Gradient Boosting, M17 Bagging, M18 Ridge, M19 sklearn MLP.

N00–N06 comparan TF-IDF/Hashing de tokens y caracteres con regresión logística, Complement NB, Multinomial NB, SVM, SGD y Extra Trees. D00–D04 entrenan CNN, BiGRU, Transformer, BiLSTM y MLP sobre secuencias UTF-8. D04 es MLP de caracteres, no una red sobre URL-v1; M19 proporciona la alternativa MLP numérica.

T00 extrae embeddings de un encoder congelado y aprende una cabeza logística; T01 ajusta adaptadores LoRA para clasificación con el encoder. G00 usa embeddings del modelo causal congelado y cabeza logística; G01 ajusta adaptadores LoRA supervisados. Q00 aprende TF-IDF e índice de vecinos sobre entrenamiento; Q01 puntúa dos continuaciones fijas de etiqueta sin ejemplos; Q02 aporta ejemplos de entrenamiento; Q03 recupera ejemplos vecinos de entrenamiento y puntúa ambas etiquetas con el modelo causal. Q01–Q03 no producen texto libre ni ejecutan instrucciones contenidas en URL. Sus scores no son probabilidades calibradas. La recuperación no consulta el test ni accede a Internet.

La GPU se emplea en redes y modelos preentrenados cuando se solicita CUDA. Los clásicos utilizan CPU salvo XGBoost y CatBoost si se activa `--gpu-trees`. LightGBM se mantiene en CPU para no presuponer soporte GPU de la compilación.

## 6. Optimización, curvas de aprendizaje y desbalance

H00–H10 comprenden baseline, candidatos predefinidos, Grid Search, Random Search, Halving Grid/Random, procesos gaussianos, TPE, CMA-ES, multiobjetivo y Hyperband. Los espacios dependen del modelo y las restricciones temporales o agrupadas se trasladan a la CV interna. H09 compara puntuación y tiempo de candidato. Los recursos de H04/H05/H10 solo se usan con clasificadores compatibles. Las búsquedas discretas exhaustivas no obedecen el presupuesto de trials. Las estrategias con espacio continuo no son equivalentes a una cuadrícula discreta; no debe atribuirse toda diferencia al algoritmo de búsqueda.

L00–L26 definen proporciones y cantidades absolutas de entrenamiento; P00–P13 definen órdenes anidados aleatorios, estratificados, por clase, fuente, dominio y fechas. El test y la validación se mantienen fijos al variar el tamaño del entrenamiento. Las cantidades imposibles o clases insuficientes se registran como incompatibles. Los límites de entrenamiento de modelos costosos se registran junto con el tamaño efectivo, y no deben compararse como si fueran el mismo tamaño de muestra.

B00–B19 incluyen distribución original, pesos equilibrados/personalizados, undersampling, oversampling, SMOTE y variantes, Tomek, ENN, NearMiss, métodos combinados, Balanced Random Forest, EasyEnsemble, RUSBoost, pesos sensibles al coste, umbral FPR 1% y simulación de prevalencia. Se aplican dentro de `imblearn.pipeline` durante fit (incluidos folds internos). La interpolación de variables manuales puede generar puntos que no corresponden a URL reales; se interpreta como experimento diagnóstico, no como generación de amenazas. La prevalencia de 0,1%, 1%, 5%, 10%, 25% y 50% se simula por cambio de prior suponiendo TPR/FPR constantes; no representa tráfico observado.

## 7. Métricas y análisis

Se calculan accuracy, balanced accuracy, precision, recall, F1, F2, MCC, ROC-AUC, average precision, FPR, FNR y matriz de confusión. TPR@FPR 1% es descriptivo de la curva del test. El umbral operativo para objetivo FPR 1% se ajusta únicamente en validación y se evalúa posteriormente en test: no se garantiza que el FPR real sea 1%. Se conservan además las métricas con umbral fijo y umbral F1 de validación. Se miden tiempo de entrenamiento, búsqueda, inferencia por lote, throughput, consumo observado RSS/CPU y VRAM PyTorch para redes. La etapa de diagnóstico registra tamaño serializado y latencia de una URL desde la cadena original. Las mediciones por lotes de representaciones numéricas pueden excluir la preparación inicial de características, que se mide por separado. Los tamaños de modelos preentrenados pueden representar solo adaptadores/cabezas y referencias a los pesos, no el tamaño total del checkpoint.

XAI: permutation importance sobre validación, SHAP y LIME opcionales, y prueba de invariancia ante variaciones de mayúsculas del esquema. Las perturbaciones se realizan offline y no representan ataques a sistemas externos. Las explicaciones no demuestran causalidad. Se generan curvas ROC/PR, matrices de confusión, comparativas por dataset, estrategia, limpieza, modelo, representación, selección, optimización, aprendizaje, muestreo y balance; gráficos de recursos, prevalencia y explicaciones; histórico de búsqueda y CSV.

## 8. Ejecución reproducible

Desde la raíz, con el entorno virtual y las dependencias instaladas:

```bash
bash scripts/run_demo.sh
bash scripts/run_all.sh --device cuda --download-weights --jobs 4 --dry-run
bash scripts/run_all.sh --device cuda --download-weights --jobs 4
```

Usar `--mode full` amplía las variantes de todos los bloques; `--factorial` añade la combinación conjunta clásica. No es aconsejable ejecutar el factorial sin un plan de cómputo y almacenamiento. `--stages` permite completar bloques de forma independiente, y `--max-runs-per-stage` limita los intentos para comprobar el funcionamiento. `--storage research/full` conserva predicciones o modelos. El fingerprint identifica configuración, contenido de datos, código, dependencias, particiones y pesos cuando se usan. El registro SQLite permite omitir resultados completados y recuperar workers locales desaparecidos. No restaura los pesos intermedios de un fit interrumpido ni los trials individuales de Optuna. Mantener el código y los archivos de entrada inmóviles durante la ejecución.

## 9. Guion de presentación de la demo

1. Mostrar el árbol del repositorio y las cinco fuentes; ejecutar `prepare_data.py` o mostrar la auditoría.
2. Enseñar la normalización y las 38 características sobre `https://example.com/account`, una URL sintética reservada para documentación.
3. Comparar S01/S02 frente a S06 mediante los solapamientos reales; explicar por qué la separación de dominios importa.
4. Mostrar el registro y las campañas, ejecutar `run_demo.sh` y repetirlo para observar la reanudación.
5. Abrir `analysis/comparison.csv`, heatmap, ROC, PR, matriz de confusión y recursos; describir las diferencias observadas en los datos reales cuando existan.
6. Mostrar NLP, redes, encoder/LLM y recuperación. Explicar que sus métricas se obtienen con la misma partición y que RAG solo indexa entrenamiento.
7. Mostrar selección de características, curvas de aprendizaje, H00 vs H07, efectos del balance y tasa de falsas alarmas ante cambios de prevalencia.
8. Abrir un modelo local de confianza generado con `--storage full` y ejecutar `scripts/predict_url.py --model RUTA/model.joblib https://example.com/account`. No abrir la URL.
9. Cerrar con las limitaciones, coste y necesidad de confirmación independiente.

## 10. Cómo redactar las conclusiones de la memoria final

Usar `comparison.csv` de la cohorte actual, no mezclar los resultados históricos o sintéticos. Mantener fijos dataset, política, manifiesto, modelo y semilla cuando se aísle otra variable. Para curvas de aprendizaje mantener fijo test/validación y usar tamaños efectivos. Presentar resultados por fold/semilla con media, dispersión y número de observaciones; los folds no son independientes. No elegir modelos con F1 de test. Los `validation_ranking_descriptive.csv` son orientativos porque mezclan escenarios, no una clasificación científica única. Reservar un conjunto final y reportar el protocolo exacto. Si se ha inspeccionado previamente ese conjunto, no describirlo como ciego.

## 11. Evidencia y limitaciones de entrega

La verificación local de esta entrega comprende 202 pruebas unitarias/integración y 27 entrenamientos sobre 600 muestras sintéticas. Se generaron 19 gráficas y 44 archivos de análisis. El entorno de verificación fue CPU, sin CUDA, sin los cinco datasets reales y sin Transformers/PEFT ni checkpoints. Se probaron selectores, representaciones, optimización aleatoria/TPE, SMOTE, ML clásico, NLP, CNN y recuperación. Las rutas GP/CMA-ES/Hyperband completas, GPU, LLM/LoRA, SHAP/LIME y la parrilla real requieren ejecución en el equipo del usuario. Los resultados sintéticos no son estimaciones de eficacia real. Los logs contienen una advertencia de convergencia en una prueba y advertencias de variables constantes en ANOVA sintético. Se conserva el historial de los módulos originales, pero los scripts históricos no constituyen una segunda implementación verificada.

Tras la verificación integrada se corrigió el protocolo de etiquetas sklearn de CatBoost. Los 20 modelos clásicos superaron una comprobación independiente de ajuste y predicción en CPU. También se comprobó el ajuste básico de las cinco redes D00–D04. La cohorte sintética de 27 resultados corresponde a la revisión inmediatamente anterior al adaptador CatBoost; se conserva como evidencia histórica identificada, no como una ejecución de todo el código final.
