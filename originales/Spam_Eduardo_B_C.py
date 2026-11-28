# -*- coding: utf-8 -*-
# Copiar cada bloque # %% en una celda de Colab, en orden.

# %%
# ====== Bibliotecas y semillas reproducibles ======
import re
import copy
import random
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             log_loss, ConfusionMatrixDisplay)
from threadpoolctl import threadpool_limits

SEMILLA = 42
random.seed(SEMILLA)
np.random.seed(SEMILLA)

# Si se pegó al final del primer avance, reutilizar sus datos originales.
if "df" in globals():
    datos_bc = df[["message", "label"]].copy()
    print("Se utilizó una copia del DataFrame del primer avance.")
else:
    ruta_csv = Path("sms_spam_collection.csv")
    if not ruta_csv.exists():
        try:
            from google.colab import files
        except ImportError as exc:
            raise FileNotFoundError("Colocá sms_spam_collection.csv junto al código.") from exc
        print("Seleccioná únicamente sms_spam_collection.csv.")
        subidos_bc = files.upload()
        if len(subidos_bc) != 1:
            raise ValueError("Cargá un solo archivo CSV y repetí esta celda.")
        ruta_csv = Path(next(iter(subidos_bc)))
    datos_bc = pd.read_csv(ruta_csv)
print("Registros recibidos:", len(datos_bc))

# %%
# ====== Preparación de los datos ======
def normalizar_bc(texto):
    return re.sub(r"\s+", " ", texto.lower()).strip()

requeridas_bc = {"message", "label"}
if not requeridas_bc.issubset(datos_bc.columns):
    raise ValueError("El CSV debe contener message y label.")
datos_bc = datos_bc[["message", "label"]].dropna().copy()
datos_bc["label"] = datos_bc["label"].astype(str).str.strip().str.lower()
if set(datos_bc["label"].unique()) != {"ham", "spam"}:
    raise ValueError("Este trabajo utiliza únicamente las etiquetas ham y spam.")
datos_bc["texto"] = datos_bc["message"].astype(str).apply(normalizar_bc)
datos_bc = datos_bc[datos_bc["texto"] != ""].copy()
conflictos_bc = datos_bc.groupby("texto")["label"].nunique()
if (conflictos_bc > 1).any():
    raise ValueError("Hay mensajes iguales con etiquetas diferentes: revisarlos antes de entrenar.")
antes_bc = len(datos_bc)
datos_bc = datos_bc.drop_duplicates(subset="texto").reset_index(drop=True)
datos_bc["objetivo"] = datos_bc["label"].map({"ham": 0, "spam": 1})
print("Duplicados normalizados eliminados:", antes_bc - len(datos_bc))
print("Mensajes únicos disponibles:", len(datos_bc))

# Reservar prueba y luego separar validación dentro del 80 % restante.
X_desarrollo_bc, X_prueba_bc, y_desarrollo_bc, y_prueba_bc = train_test_split(
    datos_bc["texto"], datos_bc["objetivo"], test_size=0.20,
    random_state=SEMILLA, stratify=datos_bc["objetivo"])
X_entrena_bc, X_val_bc, y_entrena_bc, y_val_bc = train_test_split(
    X_desarrollo_bc, y_desarrollo_bc, test_size=0.20,
    random_state=SEMILLA, stratify=y_desarrollo_bc)
assert set(X_entrena_bc).isdisjoint(set(X_prueba_bc))
assert set(X_val_bc).isdisjoint(set(X_prueba_bc))
assert set(X_entrena_bc).isdisjoint(set(X_val_bc))
resumen_datos_bc = pd.DataFrame([
    {"Conjunto": nombre, "Mensajes": len(y), "Ham": int((y == 0).sum()),
     "Spam": int((y == 1).sum())}
    for nombre, y in [("Entrenamiento", y_entrena_bc),
                     ("Validación", y_val_bc), ("Prueba", y_prueba_bc)]])
display(resumen_datos_bc)

# %%
# ====== Texto a características numéricas ======
vectorizador_bc = TfidfVectorizer(
    max_features=5000, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
X_entrena_tfidf_bc = vectorizador_bc.fit_transform(X_entrena_bc)
X_val_tfidf_bc = vectorizador_bc.transform(X_val_bc)
X_prueba_tfidf_bc = vectorizador_bc.transform(X_prueba_bc)
print("Dimensiones del entrenamiento:", X_entrena_tfidf_bc.shape)
print("Se mantienen matrices dispersas para ahorrar memoria.")

# %%
# ====== Clasificador tradicional: Naive Bayes ======
print("=== Entrenando NAIVE BAYES ===")
modelo_nb_bc = MultinomialNB(alpha=0.5)
modelo_nb_bc.fit(X_entrena_tfidf_bc, y_entrena_bc)
print("Entrenamiento de Naive Bayes completado.")

# %%
# ====== Red neuronal y seguimiento de su aprendizaje ======
print("=== Entrenando RED NEURONAL MLP ===")
red_bc = MLPClassifier(
    hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
    alpha=0.001, batch_size=64, learning_rate_init=0.001,
    random_state=SEMILLA, shuffle=True)
MAX_EPOCAS_BC = 80
PACIENCIA_BC = 8
historial_bc = {"entrenamiento": [], "validacion": []}
mejor_perdida_bc = float("inf")
sin_mejora_bc = 0
mejor_epoca_bc = 0

with threadpool_limits(limits=2):
    for epoca_bc in range(1, MAX_EPOCAS_BC + 1):
        red_bc.partial_fit(X_entrena_tfidf_bc, y_entrena_bc,
                           classes=np.array([0, 1]))
        prob_val_bc = red_bc.predict_proba(X_val_tfidf_bc)
        perdida_val_bc = log_loss(y_val_bc, prob_val_bc, labels=[0, 1])
        historial_bc["entrenamiento"].append(float(red_bc.loss_))
        historial_bc["validacion"].append(float(perdida_val_bc))
        print(f"Época {epoca_bc:02d} | pérdida entrenamiento: {red_bc.loss_:.4f}"
              f" | pérdida validación: {perdida_val_bc:.4f}")
        if perdida_val_bc < mejor_perdida_bc - 0.0001:
            mejor_perdida_bc = perdida_val_bc
            mejor_red_bc = copy.deepcopy(red_bc)
            mejor_epoca_bc = epoca_bc
            sin_mejora_bc = 0
        else:
            sin_mejora_bc += 1
        if sin_mejora_bc >= PACIENCIA_BC:
            print("Detención temprana: la validación dejó de mejorar.")
            break
modelo_red_bc = mejor_red_bc
print("Red seleccionada: época", mejor_epoca_bc)

# %%
# ====== Evaluación final sobre los mismos mensajes de prueba ======
modelos_bc = {"Naive Bayes": modelo_nb_bc, "Red neuronal MLP": modelo_red_bc}
predicciones_bc = {}
filas_resultados_bc = []
with threadpool_limits(limits=2):
    for nombre_bc, modelo_bc in modelos_bc.items():
        pred_bc = modelo_bc.predict(X_prueba_tfidf_bc)
        predicciones_bc[nombre_bc] = pred_bc
        filas_resultados_bc.append({
            "Modelo": nombre_bc,
            "Exactitud": accuracy_score(y_prueba_bc, pred_bc),
            "Precisión spam": precision_score(y_prueba_bc, pred_bc, pos_label=1, zero_division=0),
            "Recall spam": recall_score(y_prueba_bc, pred_bc, pos_label=1, zero_division=0)})
resultados_bc = pd.DataFrame(filas_resultados_bc).set_index("Modelo")
print("=== Resumen de resultados en prueba (%) ===")
display((resultados_bc * 100).round(2))
referencia_bc = accuracy_score(y_prueba_bc, np.zeros(len(y_prueba_bc), dtype=int))
print(f"Referencia sin aprendizaje (siempre ham): exactitud {referencia_bc:.2%}")
for nombre_bc, fila_bc in resultados_bc.iterrows():
    print(f"{nombre_bc}: exactitud {fila_bc['Exactitud']:.2%} | "
          f"precisión {fila_bc['Precisión spam']:.2%} | recall {fila_bc['Recall spam']:.2%}")

# %%
# ====== Comparación visual, como en los ejemplos de clase ======
ax_bc = (resultados_bc * 100).plot(kind="bar", figsize=(9, 5), rot=0)
ax_bc.set_title("Comparación de clasificadores de spam")
ax_bc.set_ylabel("Porcentaje (%)")
ax_bc.set_xlabel("Modelo")
ax_bc.set_ylim(0, 112)
for contenedor_bc in ax_bc.containers:
    ax_bc.bar_label(contenedor_bc, fmt="%.1f", fontsize=9)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(historial_bc["entrenamiento"], label="Entrenamiento (con regularización)")
plt.plot(historial_bc["validacion"], label="Validación")
plt.axvline(mejor_epoca_bc - 1, linestyle="--", color="gray", label="Red seleccionada")
plt.title("Aprendizaje de la red neuronal")
plt.xlabel("Índice de época (0 corresponde a época 1)")
plt.ylabel("Pérdida")
plt.legend()
plt.tight_layout()
plt.show()

fig_bc, ejes_bc = plt.subplots(1, 2, figsize=(10, 4))
for eje_bc, (nombre_bc, pred_bc) in zip(ejes_bc, predicciones_bc.items()):
    ConfusionMatrixDisplay.from_predictions(
        y_prueba_bc, pred_bc, labels=[0, 1], display_labels=["Ham", "Spam"],
        cmap="Blues", colorbar=False, ax=eje_bc)
    eje_bc.set_title(nombre_bc)
    eje_bc.set_xlabel("Predicción")
    eje_bc.set_ylabel("Clase real")
plt.tight_layout()
plt.show()

# %%
# ====== Clasificar mensajes nuevos con los dos modelos ======
def clasificar_mensaje_bc(mensaje):
    if not isinstance(mensaje, str) or not mensaje.strip():
        raise ValueError("Escribí un mensaje de texto no vacío.")
    entrada_bc = vectorizador_bc.transform([normalizar_bc(mensaje)])
    if entrada_bc.nnz == 0:
        raise ValueError("El mensaje no contiene términos del vocabulario aprendido.")
    filas_bc = []
    with threadpool_limits(limits=2):
        for nombre_bc, modelo_bc in modelos_bc.items():
            clase_bc = int(modelo_bc.predict(entrada_bc)[0])
            filas_bc.append({"Modelo": nombre_bc,
                             "Clasificación": "Spam" if clase_bc == 1 else "Ham"})
    return pd.DataFrame(filas_bc)

mensajes_demo_bc = [
    "Congratulations! You have won a free prize. Call now to claim it.",
    "Hi, are we still meeting for lunch tomorrow?"]
for mensaje_bc in mensajes_demo_bc:
    print("\nMensaje:", mensaje_bc)
    display(clasificar_mensaje_bc(mensaje_bc))

# Para probar otro mensaje, cambiá el texto de la línea siguiente:
# display(clasificar_mensaje_bc("Escribí aquí un mensaje en inglés"))

