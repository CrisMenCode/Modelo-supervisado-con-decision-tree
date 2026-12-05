# Modelo supervisado: Árbol de decisión (estrés)

## Descripción
Entrenamiento de un modelo de clasificación con `DecisionTreeClassifier` de scikit-learn sobre el dataset `estres_dataset.csv`. El modelo entrenado se guarda en `modelo_estres.pkl` y se sirve mediante una API con FastAPI.

## Archivos
- `entrenar.py`: carga el dataset, entrena el árbol de decisión, evalúa el modelo y guarda `modelo_estres.pkl`.
- `main.py`: API con FastAPI que carga el modelo y realiza predicciones.
- `estres_dataset.csv`: dataset de entrenamiento.
- `modelo_estres.pkl`: modelo entrenado.
- `requirements.txt`: dependencias del proyecto.

## Instalación
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso
1. Entrenar el modelo:
```bash
python entrenar.py
```

2. Ejecutar la API:
```bash
uvicorn main:app --reload
```

Luego abre `http://127.0.0.1:8000/docs` para probar las predicciones.


## Autor
Cristian Felipe Meneses Jiménez
