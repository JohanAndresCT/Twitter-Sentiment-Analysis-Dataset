# Twitter Sentiment Analysis

Clasificador de sentimientos para tweets relacionados con aerolíneas
(proyecto de Redes Neuronales, Univalle 2026-2). El programa
clasifica cada tweet en una de tres categorías:

- `negative`
- `neutral`
- `positive`

La **Entrega 1** usa un MLP y la **Entrega 2** una RNN simple y una GRU
(ver [Entrega 2](#entrega-2-modelos-recurrentes-rnn-y-gru)).

El flujo de la Entrega 1 utiliza:

1. Limpieza básica del texto.
2. Representación TF-IDF con unigramas y bigramas.
3. Un MLP implementado con TensorFlow/Keras.
4. Pesos de clase para reducir el efecto del desbalance del dataset.
5. Evaluación con accuracy, F1, reporte por clase y matriz de confusión.
6. Un programa de línea de comandos para probar tweets nuevos.

## Estructura del proyecto

```text
src/
  entrega1_mlp/          Entrega 1: MLP con TF-IDF
    make_split.py        Generación de los splits (data/train|val|test.csv)
    preprocess.py        Limpieza y vectorización TF-IDF
    model.py             Construcción del MLP
    train.py             Entrenamiento y guardado del modelo
    evaluate.py          Métricas y figuras de evaluación
    predict.py           Demo para clasificar tweets nuevos
    experiments.py       Comparación de configuraciones del MLP
  entrega2_rnn/          Entrega 2: SimpleRNN y GRU
    download_data.py     Descarga del dataset desde Kaggle
    preprocess.py        Preprocesamiento para las RNN (genera preprocessed/)
    audit_preprocess.py  Verificación de los datos preprocesados
    model.py             Modelos SimpleRNN y GRU
    common.py            Utilidades compartidas (rutas, datos, entrenamiento)
    glove.py             Matriz de embeddings preentrenados GloVe Twitter
    experiments.py       Ajuste de hiperparámetros
    train.py             Entrenamiento de los modelos finales
    evaluate.py          Evaluación en test y comparación con el MLP
    semillas.py          Robustez: varias semillas, media ± desviación
    predict.py           Demo con la SimpleRNN / GRU

data/
  Tweets.csv             Dataset original
  train.csv, val.csv, test.csv   Splits de la Entrega 1
  entrega1/              Tabla de experimentos del MLP
  entrega2/              Experimentos, mejor configuración y comparación de modelos

preprocessed/            Datos listos para las RNN (Entrega 2)
  rnn_data.npz, vocab.json, metadata.json, clean_splits/
  glove_twitter_100d.npy, glove_cobertura.json   Embeddings GloVe del vocabulario

notebooks/               EDA y MLP (Entrega 1)

figuras/
  entrega1/              EDA, curvas y matriz de confusión del MLP
  entrega2/              Curvas, matrices, experimentos y comparación

artifacts/               Modelos entrenados (no se suben a Git)
  entrega1/              best_model.keras, preprocessing.pkl, metrics.json, ...
  entrega2/              rnn.keras, gru.keras, mlp.keras, historiales, ...
```

La carpeta `artifacts/` se crea después del entrenamiento y está ignorada por
Git porque contiene modelos y resultados generados.

## Requisitos

- Windows.
- Python 3.10 o superior.
- Dependencias de [`requirements.txt`](requirements.txt).

Se recomienda ejecutar los comandos desde la raíz del proyecto. En PowerShell,
la carpeta actual puede cambiarse con:

```powershell
cd "ruta\al\proyecto"
```

## 1. Instalar las dependencias

Crear un entorno virtual es opcional, pero recomendado:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Instalar las dependencias:

```powershell
python -m pip install -r requirements.txt
```

Comprobar que TensorFlow está disponible:

```powershell
python -c "import tensorflow as tf; print(tf.__version__)"
```

En Windows, TensorFlow puede mostrar un aviso indicando que no se utilizará GPU.
Eso no impide ejecutar el proyecto: el entrenamiento se realiza con CPU.

## 2. Comprobar los datos

Los splits ya incluidos en `data/` son:

- `train.csv`: entrenamiento.
- `val.csv`: validación.
- `test.csv`: evaluación final.

Cada archivo debe contener las columnas:

```text
text,airline_sentiment
```

Si es necesario regenerar los splits a partir de `Tweets.csv`, ejecutar:

```powershell
python src/entrega1_mlp/make_split.py
```

El script utiliza una semilla fija (`42`) y división estratificada para conservar
la proporción de clases.

## 3. Entrenar el modelo

Ejecutar:

```powershell
python src/entrega1_mlp/train.py
```

El entrenamiento:

1. Lee `train.csv`, `val.csv` y `test.csv`.
2. Limpia menciones, enlaces, símbolos y convierte el texto a minúsculas.
3. Ajusta TF-IDF únicamente con el conjunto de entrenamiento.
4. Convierte las etiquetas a números.
5. Calcula pesos de clase para compensar el desbalance.
6. Entrena un MLP de dos capas ocultas.
7. Aplica `EarlyStopping`.
8. Guarda el mejor modelo según `val_loss`.

El MLP actual tiene:

- Primera capa oculta: 128 neuronas.
- Segunda capa oculta: 64 neuronas.
- Activación: ReLU.
- Dropout: 0.5.
- Optimizador: Adam.
- Learning rate: 0.0001.
- Batch size: 64.
- Máximo de épocas: 20.

Al terminar deben existir en `artifacts/entrega1/`:

```text
best_model.keras
model.keras
preprocessing.pkl
history.csv
training_log.csv
```

El archivo `best_model.keras` es el que se utiliza para evaluar y predecir.

## 4. Evaluar el modelo

Después del entrenamiento, ejecutar:

```powershell
python src/entrega1_mlp/evaluate.py
```

Este comando evalúa el modelo sobre `data/test.csv` y genera:

```text
artifacts/entrega1/metrics.json
artifacts/entrega1/classification_report.txt
artifacts/entrega1/confusion_matrix.png
artifacts/entrega1/loss_curves.png
```

También imprime las métricas principales en la terminal.

### Métricas que se deben revisar

- **Accuracy**: proporción total de predicciones correctas.
- **F1 macro**: promedio del F1 de las tres clases, dando el mismo peso a cada
  clase. Es especialmente importante porque el dataset está desbalanceado.
- **F1 weighted**: promedio ponderado según la cantidad de ejemplos de cada
  clase.
- **Reporte por clase**: muestra precision, recall, F1 y cantidad de ejemplos
  para `negative`, `neutral` y `positive`.
- **Matriz de confusión**: permite observar qué clases se confunden entre sí.
- **Curvas de pérdida**: permiten identificar sobreajuste.

Para leer rápidamente las métricas:

```powershell
Get-Content artifacts\entrega1\metrics.json
Get-Content artifacts\entrega1\classification_report.txt
```

Como referencia, una ejecución validada produjo aproximadamente:

```text
accuracy:    0.7657
f1_macro:    0.7244
f1_weighted: 0.7738
n_test:      2168
```

Esos son los valores reportados en la Entrega 1. Con el entorno actual
(TensorFlow 2.22) la misma ejecución da `accuracy 0.7837`, `f1_macro 0.7382`
y `f1_weighted 0.7874`: los valores pueden variar si se modifican los
hiperparámetros, los datos o la versión de las dependencias.

## 5. Ejecutar el demo de predicción

El programa recibe el texto del tweet como argumento:

```powershell
python src/entrega1_mlp/predict.py "I love this airline and the flight was excellent"
```

También acepta tweets con espacios y menciones:

```powershell
python src/entrega1_mlp/predict.py "@JetBlue I love this amazing flight!"
```

El resultado esperado tiene este formato:

```text
Sentimiento: positive
Confianza: 94.31%
```

El demo utiliza el mismo TF-IDF y el mismo codificador de etiquetas guardados
durante el entrenamiento. Esto es importante: un tweet nuevo debe pasar por
exactamente el mismo preprocesamiento que los datos usados para entrenar.

## 6. Comprobación completa, paso a paso

Para verificar que todo funciona desde cero:

### Paso 1: instalar dependencias

```powershell
python -m pip install -r requirements.txt
```

### Paso 2: entrenar

```powershell
python src/entrega1_mlp/train.py
```

Verificar que el comando termine mostrando:

```text
Modelo y artefactos guardados en ...\artifacts\entrega1
```

### Paso 3: confirmar los artefactos

```powershell
Get-ChildItem artifacts\entrega1
```

Deben aparecer el modelo, el preprocesamiento y los archivos de historial.

### Paso 4: evaluar

```powershell
python src/entrega1_mlp/evaluate.py
```

Verificar que:

- Se impriman `accuracy`, `f1_macro`, `f1_weighted` y `n_test`.
- Se cree `metrics.json`.
- Se cree `classification_report.txt`.
- Se creen `confusion_matrix.png` y `loss_curves.png`.

### Paso 5: comprobar la demo

```powershell
python src/entrega1_mlp/predict.py "My flight was delayed and the service was terrible"
python src/entrega1_mlp/predict.py "The flight was okay, nothing special"
python src/entrega1_mlp/predict.py "The airline was excellent and very helpful"
```

Las predicciones no tienen que ser perfectas, pero deberían producir una clase
y un porcentaje de confianza en todos los casos.

## Problemas frecuentes

### `ModuleNotFoundError: No module named 'tensorflow'`

Instalar las dependencias y verificar que se está utilizando el mismo Python:

```powershell
python -m pip install -r requirements.txt
python -c "import tensorflow"
```

### `Faltan artefactos. Ejecuta primero: python src/entrega1_mlp/train.py`

El modelo todavía no fue entrenado o se eliminó la carpeta `artifacts/`.
Ejecutar:

```powershell
python src/entrega1_mlp/train.py
```

### El entrenamiento tarda varios minutos

El vector TF-IDF y el MLP se ejecutan en CPU en Windows. Es normal que el primer
entrenamiento tarde más que las predicciones posteriores.

### Advertencia de GPU de TensorFlow

La advertencia sobre GPU en Windows no es un error. Para este proyecto se puede
continuar utilizando CPU.

## Cambiar el modelo para experimentar

La arquitectura se cambia en [`src/entrega1_mlp/model.py`](src/entrega1_mlp/model.py). Por ejemplo:

```python
model = construir_mlp(
    input_dim=x_train.shape[1],
    hidden_units=(256, 128, 64),
    dropout=0.4,
    learning_rate=0.0005,
)
```

Los resultados de cada configuración deben registrarse aparte para comparar
accuracy y, especialmente, F1 macro. El modelo seleccionado debe volver a
entrenarse y evaluarse con:

```powershell
python src/entrega1_mlp/train.py
python src/entrega1_mlp/evaluate.py
```

Para ejecutar una comparación reproducible de tres configuraciones:

```powershell
python src/entrega1_mlp/experiments.py
```

El script compara la configuración base con una alternativa con mayor dropout
y otra red más profunda. Las configuraciones se comparan usando únicamente el
conjunto de validación y se ordenan por `val_f1_macro`. El resultado se guarda
en:

```text
artifacts/entrega1/experiments.csv
```

Esta tabla sirve para documentar el ajuste de parámetros en el reporte. Después
de seleccionar una configuración, se debe ajustar `src/entrega1_mlp/train.py`, entrenar de
nuevo y ejecutar `src/entrega1_mlp/evaluate.py` una sola vez sobre test para reportar el
resultado final.

## Entrega 2: modelos recurrentes (RNN y GRU)

La segunda entrega pide entrenar y evaluar **dos modelos** con el mismo dataset:

1. Una **RNN sin memoria** (`SimpleRNN`).
2. Una **RNN con memoria** (se eligió **GRU**).

Igual que en la Entrega 1, se debe entregar el código (Keras/TensorFlow), un
reporte técnico (resumen, introducción, datos, arquitectura, ajuste de
parámetros, análisis de resultados, conclusiones y bibliografía) y una
presentación de máximo 10 minutos con demo ejecutable.

### Datos de entrada

El MLP usa TF-IDF, pero las RNN necesitan la secuencia de palabras en orden.
Por eso tienen un preprocesamiento propio (`src/entrega2_rnn/preprocess.py`), el mismo
para la RNN simple y la GRU, cuyo resultado está en `preprocessed/`:

```text
preprocessed/
  rnn_data.npz       X_train, y_train, X_val, y_val, X_test, y_test
  vocab.json         palabra -> id (0 = <pad>, 1 = <oov>)
  metadata.json      vocab_size, max_len, label_map, class_weight, ...
  clean_splits/      train.csv, val.csv, test.csv con el texto limpio
```

Resumen del preprocesamiento:

- Limpieza: entidades HTML, URLs -> `http`, menciones -> `@user`.
- Se eliminan tweets duplicados y tweets con etiquetas contradictorias
  (14 640 -> 14 268 filas).
- Split estratificado 70/15/15 con semilla 42: 9 987 / 2 140 / 2 141.
- Tokenización en minúsculas; vocabulario construido **solo con train**
  (palabras con al menos 2 apariciones): 5 137 tokens.
- Secuencias de largo `max_len = 31` (percentil 99), padding `"pre"`.
- Etiquetas: `negative = 0`, `neutral = 1`, `positive = 2`.

Para verificar que los datos están bien:

```powershell
python src/entrega2_rnn/audit_preprocess.py
```

Los archivos `vocab.json` y los CSV se guardaron en UTF-8 (contienen emojis).
Al abrirlos desde Python usar siempre `encoding="utf-8"`.

### Arquitectura

Los dos modelos están en [`src/entrega2_rnn/model.py`](src/entrega2_rnn/model.py) y tienen la
misma estructura; solo cambia la capa recurrente, para que la comparación
entre "sin memoria" y "con memoria" sea justa:

```text
tokens (31) -> Embedding(5137, 100, mask_zero=True) -> SpatialDropout1D(0.2)
            -> SimpleRNN(64)  |  GRU(64)
            -> Dropout(0.3) -> Dense(3, softmax)
```

| Modelo     | Capa recurrente | Parámetros recurrentes | Parámetros totales |
|------------|-----------------|-----------------------:|-------------------:|
| RNN simple | `SimpleRNN(64)` | 10 560                 | 524 455            |
| GRU        | `GRU(64)`       | 31 872                 | 545 767            |

La GRU tiene unas tres veces más parámetros en la capa recurrente porque
calcula, además del estado candidato, las compuertas de actualización y de
reinicio.

Decisiones de diseño (útiles para el reporte):

- **Embedding entrenado desde cero** con `mask_zero=True`: la red ignora las
  posiciones de padding (id 0).
- **Padding "pre"**: las palabras reales quedan al final de la secuencia,
  justo antes del estado que se usa para clasificar. Esto ayuda sobre todo a
  la `SimpleRNN`, que olvida rápido por el desvanecimiento del gradiente.
- **`clipnorm=1.0`** en Adam: limita la explosión de gradientes que puede
  aparecer al propagar hacia atrás en el tiempo (BPTT).
- **Dropout** después del Embedding y antes de la salida para reducir el
  sobreajuste (el dataset es pequeño: ~10 000 tweets).
- **Pérdida `sparse_categorical_crossentropy`**, porque las etiquetas son
  enteros 0, 1, 2.
- El desbalance de clases se maneja al entrenar con el `class_weight` que trae
  `metadata.json`.

Hiperparámetros por defecto:

| Parámetro           | Valor  |
|---------------------|--------|
| `embedding_dim`     | 100    |
| `units`             | 64     |
| `num_capas`         | 1      |
| `bidireccional`     | False  |
| `dropout_embedding` | 0.2    |
| `dropout`           | 0.3    |
| `learning_rate`     | 0.001  |
| `clipnorm`          | 1.0    |

### Uso del modelo

Ver la arquitectura y el número de parámetros de ambos modelos:

```powershell
python src/entrega2_rnn/model.py
```

Construir un modelo desde código (por ejemplo en el script de entrenamiento):

```python
import json
import numpy as np
from model import cargar_config, construir_modelo   # src/entrega2_rnn/model.py

cfg = cargar_config("preprocessed")      # vocab_size, max_len, num_classes
data = np.load("preprocessed/rnn_data.npz")
meta = json.load(open("preprocessed/metadata.json", encoding="utf-8"))
class_weight = {int(k): v for k, v in meta["class_weight"].items()}

model = construir_modelo("rnn", **cfg)   # o "gru"
model.fit(
    data["X_train"], data["y_train"],
    validation_data=(data["X_val"], data["y_val"]),
    class_weight=class_weight,
    epochs=20, batch_size=64,
)
```

Los dos modelos usan exactamente los mismos datos de `preprocessed/`, así la
única diferencia entre ellos es la capa recurrente. `vocab_size` y `max_len`
se leen de `metadata.json`; no se deben escribir a mano.

Todos los hiperparámetros se pueden cambiar al construir el modelo:

```python
model = construir_modelo("gru", **cfg, units=128, num_capas=2,
                         bidireccional=True, dropout=0.5)
```

Con embeddings preentrenados GloVe Twitter (ver más abajo):

```python
from glove import cargar_glove
model = construir_modelo("gru", **cfg, embeddings=cargar_glove(),
                         entrenar_embedding=True)   # False = vectores fijos
```

### Ajuste de parámetros

`src/entrega2_rnn/model.py` incluye `ESPACIO_BUSQUEDA` con los valores sugeridos para los
experimentos:

| Parámetro       | Valores a probar    |
|-----------------|---------------------|
| `embedding_dim` | 50, 100, 128        |
| `units`         | 32, 64, 128         |
| `num_capas`     | 1, 2                |
| `bidireccional` | False, True         |
| `dropout`       | 0.2, 0.3, 0.5       |
| `learning_rate` | 0.001, 0.0005       |

Igual que con el MLP, las configuraciones se comparan con **F1 macro en
validación**; el conjunto de test se usa una sola vez al final para reportar
el resultado de cada modelo elegido.

### Notas

- En GPU, Keras usa el kernel rápido de cuDNN para la GRU solo si el padding
  está al final (`"post"`). Con padding `"pre"` funciona igual, solo más
  lento. En CPU no hay diferencia.
- Keras puede mostrar el aviso *"does not support masking"*. Es una falsa
  alarma: se comprobó que el modelo ignora el padding. `src/entrega2_rnn/model.py` lo
  oculta.

### Entrenamiento, evaluación y demo

Todo se ejecuta desde la raíz del proyecto, en este orden:

```powershell
python src/entrega2_rnn/experiments.py   # 1. ajuste de hiperparámetros (≈ 5 min en CPU)
python src/entrega2_rnn/train.py         # 2. modelos finales: SimpleRNN, GRU y MLP
python src/entrega2_rnn/evaluate.py      # 3. métricas en test, tabla comparativa y figuras
python src/entrega2_rnn/semillas.py      # 4. robustez: 5 semillas por modelo (≈ 10 min)
python src/entrega2_rnn/predict.py       # 5. demo interactiva
```

| Script | Qué hace | Genera |
|---|---|---|
| `src/entrega2_rnn/common.py` | Rutas, carga de datos y entrenamiento compartidos | — |
| `src/entrega2_rnn/glove.py` | Matriz de embeddings GloVe Twitter para el vocabulario (ya generada) | `preprocessed/glove_twitter_100d.npy`, `preprocessed/glove_cobertura.json` |
| `src/entrega2_rnn/experiments.py` | 10 configuraciones por modelo (un cambio a la vez sobre la base, incluido GloVe), elegidas por **F1 macro en validación** | `data/entrega2/experimentos_rnn.csv`, `data/entrega2/mejor_config_rnn.json` |
| `src/entrega2_rnn/train.py` | Entrena la mejor SimpleRNN y GRU, y reentrena el MLP de la Entrega 1 con la misma división | `artifacts/entrega2/*.keras`, `history_*.csv` |
| `src/entrega2_rnn/evaluate.py` | Evalúa los tres modelos finales en test | `data/entrega2/comparacion_modelos.csv`, `figuras/entrega2/*_rnn.png`, `figuras/entrega2/*_gru.png`, `figuras/entrega2/comparacion_modelos.png`, `figuras/entrega2/experimentos_rnn.png` |
| `src/entrega2_rnn/semillas.py` | Entrena cada variante con 5 semillas y reporta media ± desviación en test | `data/entrega2/semillas.csv`, `data/entrega2/semillas_resumen.csv`, `figuras/entrega2/semillas.png` |
| `src/entrega2_rnn/predict.py` | Demo: tweet → sentimiento, con la GRU, la SimpleRNN o ambas | — |

Todos los entrenamientos usan `class_weight`, `batch_size = 64` y
`EarlyStopping(val_loss, patience=3)` con los pesos de la mejor época
(semilla 42, salvo en `semillas.py`).

Demo:

```powershell
python src/entrega2_rnn/predict.py "@united my flight was delayed 3 hours"
python src/entrega2_rnn/predict.py --modelo ambos "thank you, the crew was amazing!! :)"
python src/entrega2_rnn/predict.py            # modo interactivo; línea vacía para salir
```

**¿Por qué se reentrena el MLP?** El MLP de la Entrega 1 usó otra división
(`data/train|val|test.csv`), y algunos tweets de su train quedaron en el test
de `preprocessed/`. Para comparar los tres modelos en el mismo test se
reentrena con la misma arquitectura y TF-IDF, pero sobre la división nueva.

### Embeddings preentrenados (GloVe Twitter)

Además de aprender el Embedding desde cero, se probó iniciarlo con
**GloVe Twitter** (Pennington, Socher y Manning, 2014; 100 dimensiones,
entrenado con 2 000 millones de tweets), en dos modos:

- `glove_fijo`: los vectores no cambian durante el entrenamiento.
- `glove_ajustable`: los vectores se afinan con nuestros datos (fine-tuning).

`glove.py` mapea los tokens especiales a los de GloVe (`@user` → `<user>`,
`http` → `<url>`, números → `<number>`, `:)` → `<smile>`, `:(` → `<sadface>`,
`<3` → `<heart>`) y encuentra vector para **4 925 de 5 135 palabras (95.9 %)**.
Las que faltan son sobre todo emojis, hashtags compuestos (`unitedsucks`) y
palabras rotas del dataset; esas arrancan con vectores aleatorios.

La matriz resultante (`preprocessed/glove_twitter_100d.npy`, 2 MB) ya está en
el repositorio, así que **no hace falta descargar GloVe** para entrenar. Solo
para regenerarla: descargar `glove.twitter.27B.zip` (1,5 GB) de
<https://nlp.stanford.edu/projects/glove/> (o del espejo oficial
<https://huggingface.co/stanfordnlp/glove>) en `data/raw/glove/` y ejecutar
`python src/entrega2_rnn/glove.py`.

### Resultados

**Ajuste de hiperparámetros** (F1 macro en validación, ver
`data/entrega2/experimentos_rnn.csv` y `figuras/entrega2/experimentos_rnn.png`):
en ambos modelos gana `glove_ajustable` (SimpleRNN 0.757, GRU 0.771). Sin
GloVe, las mejores son la base para la SimpleRNN (0.747) y 32 unidades para la
GRU (0.754). `glove_fijo` ayuda a la GRU pero no a la SimpleRNN.

**Modelos finales en test** (2 141 tweets, semilla 42):

| Modelo | Parámetros | Épocas | Accuracy | F1 macro | F1 negative | F1 neutral | F1 positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP (TF-IDF) | 1 288 579 | 15 | 0.7894 | 0.7285 | 0.8741 | 0.6098 | 0.7016 |
| SimpleRNN + GloVe | 524 455 | 11 | 0.7987 | 0.7404 | 0.8802 | 0.6258 | 0.7152 |
| GRU + GloVe | 545 767 | 7 | **0.8108** | **0.7511** | **0.8856** | **0.6390** | **0.7286** |

**Robustez con 5 semillas** (test, media ± desviación; ver
`data/entrega2/semillas_resumen.csv` y `figuras/entrega2/semillas.png`):

| Variante | F1 macro | Mín – máx | Accuracy |
|---|---:|---:|---:|
| MLP (TF-IDF) | 0.728 ± 0.002 | 0.726 – 0.731 | 0.789 ± 0.001 |
| SimpleRNN (desde cero) | 0.723 ± 0.006 | 0.714 – 0.730 | 0.785 ± 0.008 |
| SimpleRNN + GloVe | 0.738 ± 0.008 | 0.726 – 0.748 | 0.803 ± 0.004 |
| GRU (desde cero) | 0.730 ± 0.005 | 0.723 – 0.734 | 0.792 ± 0.006 |
| GRU + GloVe | **0.754 ± 0.004** | **0.750 – 0.760** | **0.813 ± 0.002** |

Observaciones:

- **GRU + GloVe es claramente el mejor modelo**: su peor ejecución (0.750)
  supera a la mejor ejecución de cualquier modelo sin GloVe (0.734).
- **GloVe aporta más que la arquitectura**: sube el F1 macro ≈ 0.015 en la
  SimpleRNN y ≈ 0.024 en la GRU. Con solo ~10 000 tweets, partir de vectores
  aprendidos de 2 000 millones de tweets da al modelo conocimiento previo de
  qué palabras significan cosas parecidas.
- **Sin GloVe, GRU, SimpleRNN y MLP quedan prácticamente empatados**
  (0.723–0.730, con rangos que se solapan). Una sola ejecución no basta para
  ordenarlos; por eso se repitió con varias semillas.
- **La SimpleRNN casi no pierde frente a la GRU**: los tweets son cortos (≈ 19
  tokens) y el padding `"pre"` deja las palabras cerca del estado final, así
  que el desvanecimiento del gradiente casi no afecta. La GRU sí es más
  estable entre semillas.
- **La GRU aprovecha mejor los embeddings preentrenados**: con GloVe la
  ventaja de la GRU sobre la SimpleRNN crece de 0.007 a 0.016.
- Las RNN desde cero alcanzan su mejor `val_loss` en la época 2 y luego
  sobreajustan; con GloVe entrenan más épocas antes de sobreajustar (ver
  `figuras/entrega2/curvas_*.png`). `EarlyStopping` recupera la mejor época.
- La clase más difícil para todos es `neutral` (F1 ≈ 0.61–0.64).

## Estado actual

Actualmente están implementados:

- Limpieza y vectorización TF-IDF.
- Entrenamiento del MLP.
- Manejo del desbalance con pesos de clase.
- Early stopping y guardado del mejor modelo.
- Accuracy, F1 macro y F1 weighted.
- Reporte de clasificación.
- Matriz de confusión.
- Curvas de pérdida.
- Demo ejecutable para tweets nuevos.

Entrega 2:

- Preprocesamiento para RNN y su auditoría (`preprocessed/`).
- Modelos `SimpleRNN` y `GRU` (`src/entrega2_rnn/model.py`).
- Experimentos, entrenamiento, evaluación comparativa y demo
  (`src/entrega2_rnn/`).
- Embeddings preentrenados GloVe Twitter y estudio con varias semillas.
- Pendiente: reporte técnico y presentación.
![alt text](image.png)