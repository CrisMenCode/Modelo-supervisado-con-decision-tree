import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

CARPETA = Path(__file__).resolve().parent
RUTA_DATASET = CARPETA / "estres_dataset.csv"
RUTA_MODELO = CARPETA / "modelo_estres.pkl"
OBJETIVO = "nivel_estres"


def entrenar_y_evaluar():
    datos = pd.read_csv(RUTA_DATASET)
    predictores = datos.drop(columns=OBJETIVO)
    objetivo = datos[OBJETIVO]
    print(f"Registros cargados: {len(datos)}")
    print(f"Variables predictoras: {', '.join(predictores.columns)}")
    print(f"Variable objetivo: {OBJETIVO}")

    x_entrenamiento, x_prueba, y_entrenamiento, y_prueba = train_test_split(
        predictores, objetivo, test_size=0.20, random_state=42, stratify=objetivo
    )
    print(f"Entrenamiento: {len(x_entrenamiento)} | Prueba: {len(x_prueba)}")

    # Se da más peso a las clases menos frecuentes en el conjunto de entrenamiento.
    modelo = DecisionTreeClassifier(class_weight="balanced", random_state=42)
    modelo.fit(x_entrenamiento, y_entrenamiento)
    print(
        f"Árbol de decisión con profundidad {modelo.get_depth()} "
        f"y {modelo.get_n_leaves()} hojas"
    )

    predicciones = modelo.predict(x_prueba)
    etiquetas = modelo.classes_
    print(f"Exactitud en prueba: {accuracy_score(y_prueba, predicciones):.2%}")
    exactitud_balanceada = balanced_accuracy_score(y_prueba, predicciones)
    print(f"Exactitud balanceada en prueba: {exactitud_balanceada:.2%}")
    print("\nReporte de clasificación en prueba:")
    print(
        classification_report(
            y_prueba, predicciones, labels=etiquetas, digits=3, zero_division=0
        )
    )

    matriz = pd.DataFrame(
        confusion_matrix(y_prueba, predicciones, labels=etiquetas),
        index=pd.Index(etiquetas, name="Real"),
        columns=pd.Index(etiquetas, name="Predicción"),
    )
    print("Matriz de confusión:")
    print(matriz)

    with TemporaryDirectory(dir=RUTA_MODELO.parent) as carpeta_temporal:
        ruta_temporal = Path(carpeta_temporal) / RUTA_MODELO.name
        with ruta_temporal.open("wb") as archivo:
            pickle.dump(modelo, archivo)
        ruta_temporal.replace(RUTA_MODELO)
    print(f"\nModelo guardado en {RUTA_MODELO}")


if __name__ == "__main__":
    entrenar_y_evaluar()
