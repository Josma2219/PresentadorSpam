import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox
import os

# Crear ventana principal oculta
root = tk.Tk()
root.withdraw()


# ==========================================
# FUNCIÓN PARA CARGAR DATASET
# ==========================================

def cargar_dataset(numero):

    while True:

        # Seleccionar archivo
        archivo = filedialog.askopenfilename(
            title=f"Seleccionar dataset {numero}",
            filetypes=[("Archivos CSV", "*.csv")]
        )

        if not archivo:
            print("Operación cancelada.")
            return None

        try:
            # Leer CSV
            df = pd.read_csv(archivo, encoding="utf-8-sig")

            nombre = os.path.basename(archivo)

            # Mostrar información
            informacion = (
                f"DATASET {numero}\n\n"
                f"Archivo: {nombre}\n"
                f"Registros: {len(df)}\n"
                f"Columnas: {list(df.columns)}\n\n"
                f"¿Confirmas este dataset?"
            )

            confirmar = messagebox.askyesno(
                f"Confirmar dataset {numero}",
                informacion
            )

            if confirmar:

                print(f"\nDataset {numero} confirmado:")
                print(f"Archivo: {nombre}")
                print(f"Registros: {len(df)}")

                return df

        except Exception as error:

            messagebox.showerror(
                "Error",
                f"No se pudo leer el archivo:\n{error}"
            )


# ==========================================
# CARGAR PRIMER DATASET
# ==========================================

print("Selecciona el primer dataset...")

dataset1 = cargar_dataset(1)

if dataset1 is None:
    root.destroy()
    raise SystemExit


# ==========================================
# CARGAR SEGUNDO DATASET
# ==========================================

print("\nSelecciona el segundo dataset...")

dataset2 = cargar_dataset(2)

if dataset2 is None:
    root.destroy()
    raise SystemExit


# ==========================================
# VALIDAR COLUMNAS
# ==========================================

if list(dataset1.columns) != list(dataset2.columns):

    messagebox.showerror(
        "Columnas incompatibles",
        "Los datasets no tienen exactamente las mismas columnas.\n\n"
        f"Dataset 1: {list(dataset1.columns)}\n"
        f"Dataset 2: {list(dataset2.columns)}"
    )

    root.destroy()
    raise SystemExit


# ==========================================
# UNIR DATASETS
# ==========================================

dataset_final = pd.concat(
    [dataset1, dataset2],
    ignore_index=True
)


# ==========================================
# GUARDAR RESULTADO
# ==========================================

ruta = filedialog.asksaveasfilename(
    title="Guardar dataset combinado",
    defaultextension=".csv",
    initialfile="dataset_combinado.csv",
    filetypes=[("Archivos CSV", "*.csv")]
)

if not ruta:
    print("Guardado cancelado.")
    root.destroy()
    raise SystemExit

dataset_final.to_csv(
    ruta,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# MOSTRAR RESULTADOS
# ==========================================

total1 = len(dataset1)
total2 = len(dataset2)
total_final = len(dataset_final)

resultado = (
    "DATASETS UNIDOS CORRECTAMENTE\n\n"
    f"Dataset 1: {total1} registros\n"
    f"Dataset 2: {total2} registros\n"
    f"TOTAL: {total_final} registros\n\n"
)

if "label" in dataset_final.columns:

    conteo = dataset_final["label"].value_counts()

    resultado += "DISTRIBUCIÓN:\n"

    for categoria, cantidad in conteo.items():
        resultado += f"{categoria}: {cantidad}\n"

resultado += f"\nArchivo guardado en:\n{ruta}"

print("\n" + resultado)

messagebox.showinfo(
    "Proceso completado",
    resultado
)

root.destroy()