# DMA-ExamenFinal
Exámen final de la materia Data Mining Avanzado de la Maestría en Ciencia de Datos de la Universidad Austral (cohorte virtual 2026-2027)

# Pipeline Reutilizable 

## Proposito del proyecto
Este repositorio integra los modulos desarrollados durante el examen en un flujo de trabajo reproducible para resolver tareas de clasificacion y regresion sobre datos tabulares heterogeneos (variables numericas y categoricas combinadas con valores faltantes).

## Estructura del repositorio
- `data/`: respaldo de los datasets originales obtenidos desde OpenML.
- `src/toolkit.py`: libreria con funciones encapsuladas para todas las mini-practicas:
  - `plot_learning_curves()` (Ejercicio 1): curvas de aprendizaje entrenamiento vs. validacion.
  - `build_lstm_forecaster()` (Ejercicio 2): construccion de red LSTM para series temporales.
  - `plot_svm_boundaries()` (Ejercicio 3): fronteras de decision 2D y vectores soporte en SVM.
  - `evaluate_model()` (Ejercicio 4): validacion cruzada k-fold con media y desvio estandar.
  - `explore_2d()` (Ejercicio 5): proyeccion bidimensional comparando PCA, Kernel PCA y t-SNE.
  - `profile_clusters()` (Ejercicio 6): perfilado estadistico de grupos y coeficiente de silueta.
  - `explain_model()` (Ejercicio 7): importancia de variables por permutacion.
  - `genetic_feature_selection()` (Ejercicio 8): seleccion de variables mediante algoritmo genetico binario.
  - `fit_survival_analysis()` (Ejercicio 9): curvas de Kaplan-Meier y regresion de Cox.
- `notebooks/`: flujos completos aplicados a *Adult Income* (`01_adult_clasificacion.ipynb`) y *Ames House Prices* (`02_ames_regresion.ipynb`).
- `reports/`: graficos y tablas comparativas exportadas automaticamente.

## Instalacion del entorno
1. Crear y activar un entorno virtual de Python (version 3.10 o superior).
2. Instalar las dependencias listadas:
   ```bash
   pip install -r requirements.txt
   ```

## Como ejecutar el pipeline sobre un dataset nuevo
1. Cargar el nuevo dataset separando las variables predictoras (`X`) de la variable objetivo (`y`), y dividir en entrenamiento y prueba con `train_test_split(..., random_state=42)`.
2. Identificar las listas de columnas numericas y categoricas mediante `X.select_dtypes(...)`.
3. Instanciar el `ColumnTransformer` definido en los notebooks (`preproceso`) conectando los sub-pipelines de imputacion, escalado y codificacion one-hot.
4. Encadenar `preproceso` con el estimador deseado dentro de un `sklearn.pipeline.Pipeline`.
5. Invocar `evaluate_model(pipeline, X_train, y_train)` para obtener las metricas con validacion cruzada y `explain_model(pipeline, X_test, y_test)` para analizar la importancia de variables.


