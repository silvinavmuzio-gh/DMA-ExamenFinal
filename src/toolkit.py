import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import is_classifier, clone
from sklearn.model_selection import learning_curve, cross_validate, StratifiedKFold, KFold
from sklearn.svm import SVC
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
from sklearn.inspection import permutation_importance
from sklearn.metrics import silhouette_score


# ==============================================================================
# EJERCICIO 1: Curvas de aprendizaje (Redes Neuronales y capacidad)
# ==============================================================================
def plot_learning_curves(model, X, y, cv=5, scoring=None, save_path=None):
    # Calcula y grafica las curvas de aprendizaje (entrenamiento vs. validacion)
    # a medida que aumenta el tamano de la muestra.
    #    
    #Parametros:
    #    model: estimador o Pipeline de scikit-learn.
    #    X: matriz o DataFrame con variables predictoras.
    #    y: vector o Serie con la variable objetivo.
    #    cv: cantidad de particiones o validador cruzado.
    #    scoring: metrica a evaluar (si es None, usa accuracy o R2 por defecto).
    #    save_path: ruta opcional para guardar la imagen en disco.
    # Devuelve:
    #    Figura de matplotlib con el grafico generado.

    if scoring is None:
        scoring = "accuracy" if is_classifier(model) else "r2"

    train_sizes, train_scores, val_scores = learning_curve(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        train_sizes=np.linspace(0.1, 1.0, 6),
        n_jobs=-1
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_mean, "o-", color="#1f77b4", label="Entrenamiento")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#1f77b4")

    ax.plot(train_sizes, val_mean, "s-", color="#ff7f0e", label="Validacion")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#ff7f0e")

    ax.set_title("Curva de aprendizaje")
    ax.set_xlabel("Cantidad de ejemplos de entrenamiento")
    ax.set_ylabel(f"Metrica ({scoring})")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig


# ==============================================================================
# EJERCICIO 2: Series temporales con LSTM (Arquitecturas profundas)
# ==============================================================================
def build_lstm_forecaster(window_size=12, units=32, random_state=42):
    # Construye y compila una red LSTM sencilla para prediccion univariada de
    # series temporales a partir de una ventana deslizante.

    # Parametros:
    #    window_size: cantidad de pasos previos utilizados como entrada.
    #    units: cantidad de unidades ocultas en la capa LSTM.
    #    random_state: semilla para reproducibilidad de pesos iniciales.
    # Devuelve:
    #    Modelo secuencial de Keras compilado listo para entrenar.

    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Input, LSTM, Dense

    tf.keras.utils.set_random_seed(random_state)

    model = Sequential([
        Input(shape=(window_size, 1)),
        LSTM(units=units),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

# ==============================================================================
# EJERCICIO 3: Fronteras de decision y vectores soporte (SVM)
# ==============================================================================
def plot_svm_boundaries(X, y, configs=None, random_state=42, save_path=None):
    # Entrena modelos SVM con distintas configuraciones de kernel, C y gamma
    # sobre un dataset bidimensional y grafica sus fronteras de decision
    # destacando los vectores soporte.

    # Parametros:
    #    X: matriz o DataFrame de 2 variables (2 columnas).
    #    y: vector con las etiquetas de clase.
    #    configs: lista de diccionarios con parametros para SVC (kernel, C, gamma).
    #    random_state: semilla fija para reproducibilidad.
    #    save_path: ruta opcional para guardar la figura resultante.
    # Devuelve:
    #    Figura de matplotlib con la grilla de fronteras de decision.

    X_arr = np.asarray(X)
    if X_arr.shape[1] != 2:
        raise ValueError("X debe tener exactamente 2 columnas para graficar la frontera en 2D.")

    if configs is None:
        configs = [
            {"kernel": "linear", "C": 1.0},
            {"kernel": "poly", "degree": 3, "C": 1.0, "gamma": "scale"},
            {"kernel": "rbf", "C": 0.5, "gamma": 0.5},
            {"kernel": "rbf", "C": 10.0, "gamma": 2.0}
        ]

    n_modelos = len(configs)
    cols = min(3, n_modelos)
    rows = int(np.ceil(n_modelos / cols))

    margen = 0.5
    x_min, x_max = X_arr[:, 0].min() - margen, X_arr[:, 0].max() + margen
    y_min, y_max = X_arr[:, 1].min() - margen, X_arr[:, 1].max() + margen
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250),
                         np.linspace(y_min, y_max, 250))

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, params in zip(axes, configs):
        clf = SVC(**params, random_state=random_state)
        clf.fit(X_arr, y)

        Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
        ax.contour(xx, yy, Z, colors="k", linewidths=0.8, levels=[0.5])

        ax.scatter(X_arr[:, 0], X_arr[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=30, alpha=0.85)

        sv = clf.support_vectors_
        ax.scatter(sv[:, 0], sv[:, 1], s=110, facecolors="none", edgecolors="black",
                   linewidths=1.3, label=f"Vectores soporte ({len(sv)})")

        titulo = ", ".join([f"{k}={v}" for k, v in params.items()])
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Variable 1")
        ax.set_ylabel("Variable 2")
        ax.legend(loc="upper right", fontsize=8)

    for idx in range(n_modelos, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig


# ==============================================================================
# EJERCICIO 4: Validacion cruzada con k-fold (Statistical Learning Theory)
# ==============================================================================
def evaluate_model(model, X, y, k=5, random_state=42):
    # Evalua un modelo o Pipeline mediante validacion cruzada de k particiones
    # y devuelve una tabla con la media y el desvio estandar de cada metrica.

    # Parametros:
    #    model: estimador o Pipeline de scikit-learn.
    #    X: variables predictoras.
    #    y: variable objetivo.
    #    k: numero de folds para la validacion cruzada.
    #    random_state: semilla para reproducibilidad en las particiones.
    # Devuelve:
    #    DataFrame con media y desvio estandar de las metricas evaluadas.

    if is_classifier(model):
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
        scoring = {
            "Accuracy": "accuracy",
            "F1_weighted": "f1_weighted",
            "ROC_AUC": "roc_auc"
        }
    else:
        cv = KFold(n_splits=k, shuffle=True, random_state=random_state)
        scoring = {
            "RMSE": "neg_root_mean_squared_error",
            "MAE": "neg_mean_absolute_error",
            "R2": "r2"
        }

    resultados_cv = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    filas = []
    for nombre_metrica in scoring.keys():
        valores = resultados_cv[f"test_{nombre_metrica}"]
        if nombre_metrica in ["RMSE", "MAE"]:
            valores = -valores

        filas.append({
            "Metrica": nombre_metrica,
            "Media": round(float(np.mean(valores)), 4),
            "Desvio_Estandar": round(float(np.std(valores)), 4)
        })

    return pd.DataFrame(filas)


# ==============================================================================
# EJERCICIO 5: Reduccion de dimensionalidad y visualizacion 2D
# ==============================================================================
def explore_2d(X, labels=None, random_state=42, save_path=None):
    # Proyecta una matriz numerica a 2 dimensiones utilizando PCA, Kernel PCA (RBF)
    # y t-SNE, mostrando los tres graficos uno al lado del otro.
    # Parametros:
    #   X: matriz numerica ya escalada (sin valores nulos).
    #   labels: vector opcional de etiquetas o valores objetivo para colorear puntos.
    #   random_state: semilla fija para reproducibilidad.
    #   save_path: ruta opcional para guardar la figura.
    # Devuelve:
    #   Tuple con (figura matplotlib, proporcion de varianza explicada por PCA).
    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X)
    var_explicada = pca.explained_variance_ratio_.sum()

    kpca = KernelPCA(n_components=2, kernel="rbf", random_state=random_state)
    X_kpca = kpca.fit_transform(X)

    tsne = TSNE(n_components=2, random_state=random_state, init="pca", learning_rate="auto")
    X_tsne = tsne.fit_transform(X)

    proyecciones = [
        (X_pca, f"PCA (Var. explicada: {var_explicada:.1%})"),
        (X_kpca, "Kernel PCA (RBF)"),
        (X_tsne, "t-SNE")
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (datos_2d, titulo) in zip(axes, proyecciones):
        scatter = ax.scatter(
            datos_2d[:, 0],
            datos_2d[:, 1],
            c=labels,
            cmap="viridis",
            alpha=0.7,
            s=18
        )
        ax.set_title(titulo)
        ax.set_xlabel("Componente 1")
        ax.set_ylabel("Componente 2")
        if labels is not None:
            plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig, var_explicada


# ==============================================================================
# EJERCICIO 6: Perfilado de clusters (Clustering)
# ==============================================================================
def profile_clusters(X, labels):
    # Genera perfiles descriptivos de clusters sobre los datos en escala original.
    # Parametros:
    #   X: DataFrame original sin escalar.
    #   labels: etiquetas de cluster asignadas a cada fila.
    # Devuelve:
    #   Tuple con (tabla de promedios, tabla de desvio porcentual vs media global, silueta).
    df = X.copy()
    df["Cluster"] = labels

    promedios = df.groupby("Cluster").mean()
    conteo = df.groupby("Cluster").size().rename("Cantidad_Registros")
    tabla_promedios = pd.concat([conteo, promedios], axis=1)

    media_global = X.mean()
    desvio_pct = ((promedios - media_global) / media_global * 100).round(1)
    silueta = round(float(silhouette_score(X, labels)), 4)

    return tabla_promedios, desvio_pct, silueta

# ==============================================================================
# EJERCICIO 7: Interpretabilidad por permutacion (Metodos de ensamble)
# ==============================================================================
def explain_model(model, X_test, y_test, top_n=12, random_state=42, save_path=None):
    # Calcula la importancia por permutacion sobre los datos de prueba y genera
    # un grafico de barras horizontal ordenado con las variables mas influyentes.
    # Parametros:
    #   model: modelo o Pipeline entrenado.
    #   X_test: DataFrame de prueba (variables originales sin transformar).
    #   y_test: variable objetivo de prueba.
    #   top_n: cantidad maxima de variables a mostrar en el grafico.
    #   random_state: semilla para las permutaciones.
    #   save_path: ruta opcional para guardar la imagen.
    # Devuelve:
    #   Tuple con (figura matplotlib, DataFrame con importancias ordenadas).
    
    resultado = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=10,
            random_state=random_state,
            n_jobs=-1
        )
     
    nombres = X_test.columns if hasattr(X_test, "columns") else [f"Var_{i}" for i in range(X_test.shape[1])]

    df_imp = pd.DataFrame({
        "Variable": nombres,
        "Importancia_Media": resultado.importances_mean,
        "Desvio": resultado.importances_std
    }).sort_values(by="Importancia_Media", ascending=False)

    top_df = df_imp.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.4)))
    ax.barh(top_df["Variable"], top_df["Importancia_Media"], xerr=top_df["Desvio"], color="#2ca02c", alpha=0.85)
    ax.set_title(f"Importancia por permutacion (Top {len(top_df)} variables)")
    ax.set_xlabel("Caida media en el desempeno al permutar la variable")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig, df_imp

# ==============================================================================
# EJERCICIO 8: Seleccion de variables con Algoritmo Genetico Binario
# ==============================================================================
def genetic_feature_selection(estimator, X, y, n_pop=16, n_gen=10, cx_prob=0.6, mut_prob=0.1, k=5, random_state=42):
    # Ejecuta un algoritmo genetico binario para seleccionar el subconjunto optimo
    # de variables evaluando cada individuo mediante validacion cruzada k-fold.
    # Parametros:
    #   estimator: modelo base de scikit-learn a evaluar.
    #   X: DataFrame con variables predictoras.
    #   y: vector con la variable objetivo.
    #   n_pop: tamano de la poblacion por generacion.
    #   n_gen: cantidad de generaciones a evolucionar.
    #   cx_prob: probabilidad de cruce entre dos padres.
    #   mut_prob: probabilidad de mutacion por gen (bit flip).
    #   k: numero de folds en la evaluacion de aptitud.
    #   random_state: semilla para reproducibilidad.
    # Devuelve:
    #   Diccionario con mejores columnas seleccionadas, mejor score e historial.
    rng = np.random.default_rng(random_state)
    X_df = pd.DataFrame(X)
    n_features = X_df.shape[1]
    metrica_objetivo = "Accuracy" if is_classifier(estimator) else "R2"

    poblacion = rng.integers(0, 2, size=(n_pop, n_features))
    for i in range(n_pop):
        if poblacion[i].sum() == 0:
            poblacion[i, rng.integers(0, n_features)] = 1

    cache_aptitud = {}

    def evaluar_individuo(ind):
        clave = tuple(ind.tolist())
        if clave in cache_aptitud:
            return cache_aptitud[clave]
        if ind.sum() == 0:
            return -np.inf

        cols_activas = X_df.columns[ind == 1]
        tabla = evaluate_model(clone(estimator), X_df[cols_activas], y, k=k, random_state=random_state)
        score = float(tabla.loc[tabla["Metrica"] == metrica_objetivo, "Media"].values[0])
        cache_aptitud[clave] = score
        return score

    mejor_ind = None
    mejor_score = -np.inf
    historial = []

    for gen in range(n_gen):
        aptitudes = np.array([evaluar_individuo(ind) for ind in poblacion])

        idx_top = int(np.argmax(aptitudes))
        if aptitudes[idx_top] > mejor_score:
            mejor_score = aptitudes[idx_top]
            mejor_ind = poblacion[idx_top].copy()

        historial.append({"Generacion": gen + 1, "Mejor_Score": round(mejor_score, 4)})

        nueva_poblacion = [mejor_ind.copy()]
        while len(nueva_poblacion) < n_pop:
            i1, i2 = rng.choice(n_pop, size=2, replace=False)
            padre1 = poblacion[i1] if aptitudes[i1] >= aptitudes[i2] else poblacion[i2]

            i3, i4 = rng.choice(n_pop, size=2, replace=False)
            padre2 = poblacion[i3] if aptitudes[i3] >= aptitudes[i4] else poblacion[i4]

            hijo = padre1.copy()
            if rng.random() < cx_prob and n_features > 1:
                punto = int(rng.integers(1, n_features))
                hijo = np.concatenate([padre1[:punto], padre2[punto:]])

            mascara_mut = rng.random(n_features) < mut_prob
            hijo[mascara_mut] = 1 - hijo[mascara_mut]
            if hijo.sum() == 0:
                hijo[rng.integers(0, n_features)] = 1

            nueva_poblacion.append(hijo)

        poblacion = np.array(nueva_poblacion)

    columnas_elegidas = X_df.columns[mejor_ind == 1].tolist()
    return {
        "columnas_seleccionadas": columnas_elegidas,
        "cantidad_variables": len(columnas_elegidas),
        "mejor_score": round(mejor_score, 4),
        "historial": pd.DataFrame(historial)
    }

# ==============================================================================
# EJERCICIO 9: Analisis de supervivencia (Kaplan-Meier y Regresion de Cox)
# ==============================================================================
def fit_survival_analysis(df, duration_col, event_col, group_col, cox_covariates=None, save_path=None):
    # Ajusta curvas de supervivencia de Kaplan-Meier comparando grupos y entrena
    # un modelo de riesgos proporcionales de Cox para obtener hazard ratios.
    # Parametros:
    #   df: DataFrame con los datos de duracion, evento y covariables.
    #   duration_col: nombre de la columna de tiempo hasta el evento o censura.
    #   event_col: nombre de la columna binaria de evento (1=ocurrio, 0=censurado).
    #   group_col: columna categorica para estratificar las curvas Kaplan-Meier.
    #   cox_covariates: lista opcional de columnas para ajustar el modelo de Cox.
    #   save_path: ruta opcional para guardar el grafico de Kaplan-Meier.
    # Devuelve:
    #   Tuple con (figura matplotlib de Kaplan-Meier, tabla de hazard ratios de Cox o None).
    
    from lifelines import KaplanMeierFitter, CoxPHFitter

    fig, ax = plt.subplots(figsize=(8, 5))
    kmf = KaplanMeierFitter()

    for grupo, datos_grupo in df.groupby(group_col):
        kmf.fit(
            durations=datos_grupo[duration_col],
            event_observed=datos_grupo[event_col],
            label=str(grupo)
        )
        kmf.plot_survival_function(ax=ax, ci_show=True)

    ax.set_title(f"Curvas de supervivencia Kaplan-Meier por {group_col}")
    ax.set_xlabel("Tiempo")
    ax.set_ylabel("Probabilidad de supervivencia estimada")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    tabla_cox = None
    if cox_covariates:
        cols_modelo = [duration_col, event_col] + list(cox_covariates)
        df_cox = pd.get_dummies(df[cols_modelo].dropna(), drop_first=True)
        cph = CoxPHFitter()
        cph.fit(df_cox, duration_col=duration_col, event_col=event_col)
        tabla_cox = cph.summary[["coef", "exp(coef)", "p"]].rename(
            columns={"exp(coef)": "Hazard_Ratio"}
        ).round(4)

    return fig, tabla_cox
   
   
