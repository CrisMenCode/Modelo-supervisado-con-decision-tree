# Clasificación del nivel de estrés con un árbol de decisión

Proyecto de aprendizaje supervisado que clasifica el nivel de estrés en `bajo`, `medio` o `alto` a partir de las horas de sueño, las horas de trabajo, la actividad física y el nivel de cansancio. El árbol se entrena con scikit-learn y las predicciones se pueden consultar mediante una API de FastAPI.

## Instalación y ejecución

El proyecto se verificó con Python 3.14.4.

```bash
git clone https://github.com/CrisMenCode/Modelo-supervisado-con-decision-tree.git
cd Modelo-supervisado-con-decision-tree
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

En Windows con PowerShell, puedes crear el entorno con `py -3.14 -m venv .venv` y activarlo con `.\.venv\Scripts\Activate.ps1`.

Entrena y evalúa el árbol. El script guarda el resultado en `modelo_estres.pkl` y reemplaza el archivo incluido en el repositorio.

```bash
python entrenar.py
```

Inicia la API. También puedes ejecutar este comando directamente después de instalar las dependencias para usar el modelo incluido.

```bash
python -m uvicorn main:app --reload
```

## Consultar una predicción

Envía una solicitud `POST /predecir` con los cuatro campos numéricos del modelo. Puedes ejecutar este comando en otra terminal o usar Swagger UI. [Documentación interactiva](http://127.0.0.1:8000/docs)

```bash
curl -X POST http://127.0.0.1:8000/predecir \
  -H 'Content-Type: application/json' \
  -d '{"horas_sueno": 8.0, "horas_trabajo": 6.0, "actividad_fisica": 1.5, "nivel_cansancio": 3.0}'
```

El modelo responde con la clase predicha.

```json
{
  "prediccion": "bajo"
}
```

## Datos y evaluación

El archivo `estres_dataset.csv` contiene 300 registros. La variable objetivo es `nivel_estres`, con 250 registros de nivel `bajo`, 47 de nivel `medio` y 3 de nivel `alto`.

El entrenamiento usa una división estratificada de 240 registros para entrenamiento y 60 para prueba, con semilla `42`. El árbol asigna más peso a las clases con menos registros mediante `class_weight="balanced"`.

| Métrica en prueba | Resultado |
| --- | ---: |
| Exactitud | 86,67 % |
| Exactitud balanceada | 52,89 % |

La exactitud balanceada promedia la proporción de aciertos de cada clase. El único registro `alto` del conjunto de prueba se clasificó como `medio`, por lo que esta evaluación aporta poca evidencia sobre el desempeño en la clase `alto`. El script también imprime el reporte por clase y la matriz de confusión.

## Archivos del proyecto

| Archivo | Contenido |
| --- | --- |
| [`entrenar.py`](entrenar.py) | Carga los datos, entrena y evalúa el árbol y guarda el modelo. |
| [`main.py`](main.py) | Carga el modelo, valida la entrada y expone `POST /predecir`. |
| [`estres_dataset.csv`](estres_dataset.csv) | Registros usados para entrenar y evaluar el modelo. |
| [`modelo_estres.pkl`](modelo_estres.pkl) | Modelo entrenado en formato pickle. |
| [`requirements.txt`](requirements.txt) | Versiones de las dependencias de Python. |

## Autor

Cristian Felipe Meneses Jiménez
