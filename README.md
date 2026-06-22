
# Pipeline de Entrenamiento con Representación TORE

Este repositorio contiene los scripts necesarios para replicar el proceso de generación de datos, entrenamiento, validación y prueba de una red convolucional basada en representaciones TORE.

## Descripción general

El pipeline permite convertir eventos del dataset original en representaciones TORE, generar archivos precomputados en formato `.pt` y posteriormente entrenar una red convolucional para evaluar distintos algoritmos de optimización.

## Estructura principal del proyecto

```text
.
├── data_DISTRIBUTE/
├── TORE_Shards/
├── pre_computed_tore.py
├── EBWNet.py
├── modelo.py
├── datacleaner.py
├── sharded_tore_dataset.py
└── tore_view.py
```

## Pipeline para replicar el entrenamiento

### 1. Generación de archivos TORE precomputados

Antes de entrenar la red, es necesario generar los archivos `.pt` dentro de la carpeta `TORE_Shards`. Estos archivos contienen los datos de entrenamiento ya convertidos a la representación TORE.

Para generar estos archivos, ejecutar:

```bash
python pre_computed_tore.py
```

Este script procesa los datos originales y guarda los shards correspondientes en formato `.pt`.

### 2. Entrenamiento, validación y testeo

Una vez generados los archivos `.pt`, se puede ejecutar el entrenamiento de la red convolucional mediante:

```bash
python EBWNet.py
```

Este script se encarga de:

* Cargar los datos precomputados desde `TORE_Shards`.
* Entrenar la red convolucional.
* Validar el modelo durante el proceso de entrenamiento.
* Testear distintos algoritmos de optimización.

## Conversión del dataset a TORE

Los archivos `datacleaner.py` y `sharded_tore_dataset.py` corresponden a una traducción desde MATLAB a Python del código original asociado al paper:

https://doi.org/10.1364/AO.520652

Estos scripts permiten leer el dataset ubicado en `data_DISTRIBUTE` y realizar las conversiones necesarias desde eventos hacia la representación TORE.

## Modelo de red convolucional

La arquitectura del modelo convolucional utilizado para el entrenamiento se encuentra definida en:

```text
modelo.py
```

Este archivo contiene la implementación de la red empleada por el pipeline de entrenamiento.

## Visualización de TOREs

El archivo `tore_view.py` es un script auxiliar que permite visualizar gráficamente las representaciones TORE generadas.

Para ejecutarlo:

```bash
python tore_view.py
```

## Flujo resumido de ejecución

```bash
# 1. Generar archivos .pt con representaciones TORE
python pre_computed_tore.py

# 2. Entrenar, validar y testear la red
python EBWNet.py

# 3. Opcional: visualizar TOREs generados
python tore_view.py
```

## Notas

* La carpeta `data_DISTRIBUTE` debe contener el dataset original.
* La carpeta `TORE_Shards` almacena los archivos `.pt` generados para entrenamiento.
* Los scripts `datacleaner.py` y `sharded_tore_dataset.py` fueron adaptados desde la implementación original en MATLAB del paper mencionado.
* El entrenamiento principal se realiza desde `EBWNet.py`.
