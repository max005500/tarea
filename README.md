# SHEBRNN — Estimación de centroides Shack-Hartmann basada en eventos

Repositorio organizado con **Clean Architecture** para el precomputado, entrenamiento, evaluación y visualización de modelos recurrentes (**SHEBRNN / GRU**) y baselines autorregresivos (**AR**) sobre datos de cámara de eventos Shack-Hartmann.

## Arquitectura y estructura del repositorio

```text
.
├── src/shebrnn/                  # Código fuente principal (Clean Architecture)
│   ├── domain/                   # Reglas puras: coordenadas, densidad/subventanas, modelos AR y métricas
│   ├── infrastructure/           # Adaptadores externos: modelo PyTorch, inferencia, lectura .mat y shards .pt
│   ├── application/              # Casos de uso: preprocesamiento, entrenamiento y evaluación/comparación
│   └── presentation/             # Gráficos Matplotlib, dashboard Qt e inspección de archivos .pt
├── scripts/                      # Puntos de entrada CLI ligeros (ejecutables sin instalar el paquete)
├── tests/                        # Pruebas unitarias
├── data/
│   ├── raw/                      # Datasets originales (Data_DISTRIBUTE/, spot_ref_centers_20230730/, .xlsx, .raw)
│   └── processed/                # Shards precomputados (SHEBRNN_PT*, TORE_Shards) y sus manifest.json
├── experiments/
│   └── runs/                     # Checkpoints, curvas y reportes de entrenamiento/evaluación
├── exports/                      # Paquetes portables de inferencia (gru_20ms_portable, gru_20ms_pixeles_directos, shebrnn_portable)
├── outputs/                      # Figuras sueltas, métricas históricas, predicciones y archivos .zip
├── legacy/                       # Código y corridas históricas (ebwfnet/, shebrnn_v0/)
├── pyproject.toml                # Metadatos del paquete y comandos console_scripts
└── README.md
```

### Dirección de dependencias (Clean Architecture)

```text
presentation ──► application ──► infrastructure ──► domain
```

- **`domain`**: lógica matemática y física sin I/O ni dependencias de UI (`coordinates.py`, `density.py`, `ar_models.py`).
- **`infrastructure`**: implementación de la red PyTorch (`models/shebrnn.py`, `models/inference.py`) y acceso a datos `.mat` / shards `.pt` (`data/mat_io.py`, `data/shard_dataset.py`, `data/sequence_builder.py`).
- **`application`**: flujos ejecutables de precomputado, entrenamiento y comparación (`preprocessing/`, `training/`, `evaluation/`).
- **`presentation`**: visualizadores de `.mat`, shards, comparaciones de 100 ms, dashboard Qt e inspección de tensores.

### Instalación y pruebas

Con el entorno `opticals`:

```bash
conda activate opticals

# Opcional: instalar en modo editable para habilitar los comandos shebrnn-*
pip install --no-build-isolation --no-deps -e .

# Ejecutar toda la suite de pruebas
python -m unittest discover -s tests -t . -v
```

Todos los scripts en `scripts/` agregan `src/` automáticamente a `sys.path`, por lo que pueden ejecutarse directamente desde la raíz del proyecto sin instalación previa.

### Mapa de scripts CLI

| Script en `scripts/` | Comando instalado (`pyproject.toml`) | Propósito |
| --- | --- | --- |
| `scripts/preprocess.py` | `shebrnn-preprocess` | Precomputar shards `.pt` desde `data/raw/Data_DISTRIBUTE` |
| `scripts/prepare_subwindows.py` | `shebrnn-prepare-subwindows` | Generar índices exactos por subventanas temporales |
| `scripts/split_test.py` | `shebrnn-split-test` | Separar datasets completos en split `test` sin recomputar |
| `scripts/train.py` | `shebrnn-train` | Entrenar o retomar (`--resume`) modelos SHEBRNN |
| `scripts/evaluate.py` | `shebrnn-evaluate` | Evaluar un checkpoint sobre un split del manifest |
| `scripts/compare_subwindows.py` | `shebrnn-compare-subwindows` | Comparar redes (y AR opcional) sobre subventanas reducidas |
| `scripts/compare_ar_windows.py` | `shebrnn-compare-ar-windows` | Calibrar y comparar AR reiniciado por ventana |
| `scripts/compare_ar_balance.py` | `shebrnn-compare-ar-balance` | Comparar AR continuo y AR con equilibrio espacial |
| `scripts/compare_ar_robust.py` | `shebrnn-compare-ar-robust` | Comparación robusta GRU vs AR con múltiples semillas/densidades |
| `scripts/compare_ar_error.py` | `shebrnn-compare-ar-error` | Comparación de error SHEBRNN vs AR(1) en validación |
| `scripts/dashboard.py` | `shebrnn-dashboard` | Dashboard Qt de comparación GRU vs AR |
| `scripts/plot_mat.py` | `shebrnn-plot-mat` | Visualizar eventos, labels, AR(1) y RNN de un `.mat` |
| `scripts/plot_shards.py` | `shebrnn-plot-shards` | Visualizar ventanas desde shards `.pt` |
| `scripts/plot_100ms.py` | `shebrnn-plot-100ms` | Visualizar 100 ms con GRU 20 ms y ambos AR cada 1 ms |
| `scripts/plot_multiple_labels.py` | `shebrnn-plot-labels` | Visualizar múltiples labels consecutivos con pérdida |
| `scripts/plot_subwindow_drop.py` | `shebrnn-plot-drop` | Ejemplo visual de caída de eventos por subventanas |
| `scripts/inspect_pt.py` | `shebrnn-inspect-pt` | Inspeccionar estructura y metadatos de un archivo `.pt` |

---

## Estimar directamente el índice de centelleo

### Entrada de eventos individuales

`EventScintillationGRU` recibe un evento por paso temporal: `[x_px, y_px,
tiempo_us, polaridad]`, con coordenadas RAW del sensor, tiempo relativo al inicio
de la ventana y polaridad -1/+1. Se normalizan X e Y por las dimensiones fijas
640×480. Por defecto la entrada interna es `[x_norm, y_norm, polaridad,
log_delta]`, con `delta = t[i] - t[i-1]`, `delta[0] = 0`, y
`log_delta = log(1 + delta_us) / log(1 + duracion_us)`, igual a SHEBRNN
en su representación temporal. No se agrupan ni se truncan eventos.
La GRU tiene 16 unidades por defecto y su salida
Softplus es un único índice de centelleo. No comparte pesos con el modelo de
centroides ni con el modelo de bins descrito más abajo.

El cargador usa directamente los `.npz` originales referenciados por las fuentes
del manifest óptico preparado, manteniendo sus splits g2/g6/g8 y todas las
variantes. Por subapertura incluye todos los eventos, ordenados temporalmente,
y la etiqueta experimental `sigma2_normal` cuando `utilizable=True`; la
sincronización sigue siendo aproximada. No admite ventanas utilizables sin
eventos: informa un error explícito. Para inferencia incremental, `update`
conserva el estado entre bloques de eventos consecutivos de una misma
subapertura y ventana; reiniciarlo a `None` al comenzar otra ventana. Es
responsabilidad del llamador conservar el orden también entre bloques, usar
tiempos relativos al inicio de la ventana y pasar `previous_time_us` a
`encode_events` con el tiempo del último evento del bloque anterior; `None`
indica el primer bloque. El primer delta es cero y no codifica el silencio
antes del primer evento.
Las coordenadas RAW absolutas pueden permitir que el modelo identifique la
posición de la subapertura. El estado no cambia durante intervalos sin
eventos: la estimación se interpreta al final de la ventana fija de 100 ms.

```bash
python scripts/train_scintillation_events.py \
  --manifest data/processed/scintillation_optical/manifest.json \
  --out-root experiments/runs/scintillation_events_delta \
  --epochs 30 --batch-size 16 --hidden-size 16

# Seleccionar EPOCA por el menor valid_mse, sin usar test para la selección.
python scripts/evaluate_scintillation_events.py \
  --manifest data/processed/scintillation_optical/manifest.json \
  --checkpoint experiments/runs/scintillation_events_delta/scintillation_epoch_EPOCA.pt \
  --split test --output experiments/runs/scintillation_events_delta/test.json

python scripts/predict_scintillation_events.py \
  --checkpoint experiments/runs/scintillation_events_delta/scintillation_epoch_EPOCA.pt \
  --window ventana_eventos.pt --chunk-size 256
```

`ventana_eventos.pt` contiene `{"events": tensor[N,4], "duration_us": 100000}`
en el orden `[x, y, tiempo_us, polaridad]` anterior. Este orden difiere del
formato `[x, y, polaridad, tiempo_us]` usado por la variante de bins. Se guardan
`history.json` y `loss_curve.png` al terminar cada época; las barras muestran
el avance por batches durante entrenamiento y validación. El entrenamiento
retropropaga por toda la secuencia, sin truncarla, y puede consumir mucha más
memoria y tiempo que el modelo de bins; reducir `--batch-size` si es necesario.
Para una GRU apilada, añadir `--num-layers 2`; por defecto se usa una capa.
Para reproducir el entrenamiento anterior con tiempo desde el inicio de
ventana usar `--time-encoding absolute`. Los checkpoints antiguos siguen usando
automáticamente su representación original; no se pueden reutilizar esos
pesos con `delta` sin volver a entrenar.
Las predicciones usan la escala original del índice. La evaluación guarda
RMSE, MAE, sesgo, baseline de la media de train y predicciones CSV, tanto en
conjunto como por grabación. No se ha
establecido precisión para ventanas distintas de los 100 ms entrenados.

Para entrenar con las tres grabaciones y separar por los bloques temporales
de sus exportaciones originales, sin repartir variantes de una ventana entre
splits:

```bash
python scripts/prepare_scintillation_event_temporal.py \
  --source-manifest data/processed/scintillation_optical/manifest.json \
  --output data/processed/scintillation_events_temporal/manifest.json

python scripts/train_scintillation_events.py \
  --manifest data/processed/scintillation_events_temporal/manifest.json \
  --out-root experiments/runs/scintillation_events_temporal_delta \
  --epochs 30 --batch-size 16 --hidden-size 16 --num-layers 2
```

Los bloques proceden de las mismas grabaciones y pueden estar correlacionados;
el test así definido no mide generalización a grabaciones independientes.
Además, g8 ya se utilizó previamente para evaluar el otro modelo.

### K-fold por grabación

Este comando entrena un modelo desde cero por grabación, usando como test
externo todas las ventanas de la grabación excluida. En las otras grabaciones,
usa los bloques `valid` originales para seleccionar la época y los bloques
`train` y `test` originales para entrenar. Las variantes de una misma ventana
permanecen juntas y la escala de etiquetas se calcula solo con train del fold.
Las barras `tqdm` y gráficas funcionan por separado en cada fold.

```bash
python scripts/kfold_scintillation_events.py \
  --manifest data/processed/scintillation_events_temporal/manifest.json \
  --extra-manifests "data/centelleo dataset para test/manifest.json" \
  --out-root experiments/runs/scintillation_events_kfold_delta \
  --epochs 60 --batch-size 16 --hidden-size 32 --num-layers 2 --time-encoding delta
```

La carpeta de salida debe estar vacía. Cada fold contiene su `manifest.json`,
historial, checkpoints, gráfica y reporte `test.json`; `summary.json` resume
las métricas por grabación y el RMSE medio por fold, sin ponderar por tamaño.
`--prepare-only` crea únicamente los manifests, sin entrenar. La ejecución
completa son cuatro entrenamientos independientes y no admite reanudación.
Las variantes pueden repetir etiquetas y la validación interna comparte
grabaciones con train. Ya se consultó g13 previamente; para una estimación final
imparcial después de ajustar el modelo se necesita otra grabación reservada.

### Flujo normalizado por frame

`scripts/train_flux_frames.py` utiliza manifests `optical-flujo-frames-v1`
o `optical-flujo-frames-v2` para estimar `mati_normal = flujo / media_de_bloque - 1`. Emplea la GRU
unidireccional de SHEBRNN con dos capas de 32 unidades y salida lineal con
signo. Para cada frame toma los eventos estrictamente anteriores dentro de
un período (`round(1e6 / FPS)` µs): `[x_local_px, y_local_px, p, log_delta]`,
con `log_delta = log1p(delta_us) / log1p(periodo_us)` y primer delta cero.
Una ventana sin eventos se representa con la secuencia `[0,0,0,0]`.

El piloto reserva una grabación completa para test; usa bloques `valid` de
las demás para validación y sus restantes bloques para train. Original y
filtrado permanecen en el mismo split; test usa solo la variante original.
El límite de muestras por bloque y variante es determinista; `0` emplea
todas las muestras. La media del flujo del dataset usa el bloque completo
de tres segundos y por tanto **no es causal**; el fondo usa todo el tramo
y la sincronización es por FPS nominal, salvo que se aplique antes la
corrección descrita más abajo. El piloto no demuestra inferencia de flujo
normalizado en tiempo real.

```bash
python scripts/train_flux_frames.py \
  --manifests data/flujo/*/manifest.json \
  --heldout event_camera_20261107_055408_284787.raw \
  --out-root experiments/runs/flujo_frames_piloto \
  --epochs 5 --batch-size 64 --samples-per-block 256
```

Para K-fold por grabación, use el siguiente comando. Guarda `best.pt`,
`history.json` y `test.json` por fold, y un `summary.json` actualizado al
terminar cada fold. También actualiza `training_metrics.png` al finalizar cada
época: RMSE y baselines, correlación, sesgo y varianzas de predicción y etiqueta
para train y validación, marcando la mejor época por MSE de validación.
AdamW comienza con `lr=0.001`; `ReduceLROnPlateau` reduce la tasa a la mitad
tras tres épocas consecutivas sin mejora relativa del MSE de validación
superior a `1e-4` (`patience=2`), con mínimo `1e-5`. Cada fold reinicia el
scheduler y test no interviene. `config.json` registra la configuración y
`history.json` la tasa usada (`learning_rate`) y la de la siguiente época
(`next_learning_rate`). Las ejecuciones ya activas deben reiniciarse en una
carpeta nueva para incorporar el scheduler; no hay reanudación automática.
Por defecto utiliza todas las muestras utilizables; para
un piloto corto puede indicar `--samples-per-block 256`. La ejecución completa
puede tardar mucho y no admite reanudación automática.

Para experimentar con mayor varianza de predicción, añada `--variance-weight 0.5`
al comando de entrenamiento o K-fold. Con peso λ, la pérdida por batch es
`MSE + λ × (var(predicción) - var(etiqueta))²`, usando varianza poblacional.
Se aplica solo en train; un batch de una muestra no aporta penalización.
En validación, el scheduler y el mejor checkpoint usan
`MSE_valid + λ × (var_pred_valid - var_target_valid)²`, con varianzas del
split completo. `history.json` guarda `selection_score` y, en train,
`batch_variance_penalty`; las métricas MSE y RMSE siguen siendo sin penalizar.
La gráfica marca el checkpoint elegido con ese criterio. Por defecto λ=0
conserva el entrenamiento y selección anteriores.

Esta penalización aproxima la varianza global, no garantiza recuperar picos ni
la evolución temporal y puede aumentar el error o amplificar ruido. El peso 0.5
es un punto de partida experimental, no un valor calibrado; compare con λ=0
usando los mismos folds y examine RMSE, correlación y varianza.

```bash
python scripts/kfold_flux_frames.py \
  --manifests data/flujo/*/manifest.json \
  --out-root experiments/runs/flujo_frames_kfold \
  --epochs 40 --batch-size 64
```

Para evitar reconstruir las ventanas en cada época, primero genere shards
`.pt` con todas las muestras utilizables:

```bash
OMP_NUM_THREADS=1 python scripts/prepare_flux_shards.py \
  --manifests data/flujo/*/manifest.json \
  --out-root data/processed/flujo_frames_shards --shard-size 8192
```

La carpeta debe estar vacía o no existir. El manifest se escribe al terminar;
si se interrumpe, use otra carpeta para reiniciar. Los shards guardan las
ventanas de eventos y Δt ya codificados, la etiqueta con signo, ventanas
vacías, grabación, bloque y variante. Consumen espacio adicional y no modifican
los NPZ originales.

```bash
OMP_NUM_THREADS=1 python scripts/kfold_flux_frames.py \
  --shard-manifest data/processed/flujo_frames_shards/manifest.json \
  --out-root experiments/runs/flujo_frames_kfold_shards \
  --epochs 40 --batch-size 64 --num-workers 2
```

Cada worker lee shards distintos; durante train mezcla las muestras de grupos
de ocho shards, incluido el último grupo parcial, en vez de consumir cada shard
por separado. Mantiene como máximo un grupo de shards en memoria por worker;
no es una mezcla global de todo el dataset. Validación y test no se mezclan.
Los datos y la política de splits se conservan. Evite limitar el
entrenamiento a un único núcleo si usa varios workers.

#### Corrección de sincronización frame-eventos

Las exportaciones calculan `t_frame_eventos_us` con el FPS nominal de la
cámara normal (449 Hz), pero frente al reloj de la cámara de eventos el FPS
efectivo medido es ≈447,07 Hz (deriva de ≈1,9 frames por segundo) y la cámara
pierde frames en ráfagas (`frames_perdidos_camara` en su `parametros.txt`).
Con esos tiempos la ventana de eventos de un frame no coincide con su
etiqueta y el modelo no aprende. `scripts/align_flux_frames.py` ajusta, para
cada exportación `optical-flujo-frames-v2`, la línea de tiempo

```text
t_frame(f) = T0 + (f·(1 + β) + δ + L(f))·P0
```

con `P0 = 1e6 / fps_inicial`, `δ` y `β` por grabación y `L(f)` entero y
constante por tramos (frames perdidos acumulados). Los parámetros maximizan
la correlación entre el número de eventos de cada intervalo y `mati_normal`;
los saltos se localizan con programación dinámica. Escribe una copia
corregida y no modifica los originales:

```bash
python scripts/align_flux_frames.py \
  --manifests data/fluxaligned/*/manifest.json \
  --out-root data/fluxaligned_fix
```

`--solo-medir` informa FPS, desplazamiento y tramos sin escribir. La salida
conserva frames, etiquetas, bloques y particiones, y recalcula tiempos,
eventos e índices de historia de las variantes original y filtrada. Guarda
los tiempos anteriores en `t_frame_eventos_us_nominal` y añade
`alineacion_valida` y `frames_perdidos_previos`. Dejan de ser utilizables los
frames sin eventos exportados (extremos de cada grabación), los tramos sin
sincronía verificable y 32 frames a cada lado de cada salto. Los bloques con
saltos contienen también los eventos de los frames perdidos, que ninguna
muestra utiliza. `auditoria.json` registra por bloque y variante la
correlación en desfase 0 y el desfase de ±2 frames con mayor correlación,
que debe ser 0. Cada manifest documenta el ajuste en `correccion_alineacion`
y declara un `fps_normal` común redondeado, del que se obtiene la ventana de
entrenamiento; los tiempos usan el periodo efectivo de cada grabación.

En las cuatro grabaciones de `data/fluxaligned` el FPS efectivo resultó
447,065–447,068 Hz. Los saltos detectados son coherentes con los frames
perdidos que informa la cámara: ninguno en `234905`, 459 de 459 en `055408`,
y una parte del total en `224103` (325 de 1682) y `215230` (2403 de 9434),
donde el resto no cae en los tramos con eventos exportados. La correlación
media por bloque entre conteo de eventos y etiqueta pasó de 0,01–0,06 a
0,54–0,73.

**Limitaciones.** Es una calibración a posteriori, no una marca de tiempo
medida: usa las etiquetas de todos los bloques, incluidos valid y test, para
ajustar dos parámetros por grabación y la posición de los saltos, y alinea
al máximo de correlación, que incluye la latencia del sensor de eventos. El
desplazamiento inicial cambia entre grabaciones, por lo que no puede
aplicarse en tiempo real sin sincronización por hardware. Los frames
posteriores a los eventos exportados no se recuperan sin reexportar los
eventos desde el archivo RAW.

Los scripts de entrenamiento y de shards aceptan estos manifests; no se
pueden mezclar grabaciones corregidas y sin corregir en unos mismos shards:

```bash
OMP_NUM_THREADS=1 python scripts/prepare_flux_shards.py \
  --manifests data/fluxaligned_fix/*/manifest.json \
  --out-root data/processed/flujo_frames_aligned_fix_shards --shard-size 8192

OMP_NUM_THREADS=1 python scripts/kfold_flux_frames.py \
  --shard-manifest data/processed/flujo_frames_aligned_fix_shards/manifest.json \
  --out-root experiments/runs/flujo_frames_aligned_fix_kfold \
  --epochs 40 --batch-size 256 --num-workers 2
```

Los shards binarios para Burn deben regenerarse a partir de los shards
corregidos con `scripts/prepare_flux_burn_shards.py`; los creados antes de
la corrección conservan el desfase.

#### GRU con memoria persistente (M2)

`scripts/train_flux_stream.py` lee directamente los `.npz` corregidos
(`data/fluxaligned_fix`), sin shards. La misma GRU de dos capas y 32 unidades
recorre el flujo continuo de eventos de cada spot dentro de un bloque y su
estado se lee en cada frame, de modo que la predicción dispone de todos los
eventos anteriores del tramo y no solo de un período. El estado se reinicia al
principio de cada bloque, tras un tramo sin sincronía o sin cobertura completa,
y al cambiar `frames_perdidos_previos`. En esos límites el primer Δt se pone a
cero y se descartan los eventos del tramo sin sincronía o cobertura. Los frames
no utilizables por calidad de etiqueta no entran en la pérdida, pero sus eventos
sí alimentan el estado si el intervalo está sincronizado y completo.

Se entrena por tramos de `--chunk-frames` frames (retropropagación truncada),
propagando el estado entre tramos. Cada batch reúne `--blocks-per-batch`
bloques y cada spot es una fila. `--variance-weight λ` añade
`λ × (var(predicción) - var(etiqueta))²`, calculado temporalmente para cada
spot en el tramo y promediado entre spots con al menos dos frames utilizables.
No equivale a penalizar la varianza del bloque completo, y tramos cortos pueden
tener estimaciones ruidosas. Los valores por defecto son un bloque y ocho frames
por tramo para limitar memoria; se pueden aumentar según la GPU. Sin `--heldout` ejecuta
K-fold por grabación con la política de splits anterior:

```bash
OMP_NUM_THREADS=1 python scripts/train_flux_stream.py \
  --manifests data/fluxaligned_fix/*/manifest.json \
  --out-root experiments/runs/flujo_stream_kfold_var05 \
  --epochs 40 --variance-weight 0.5
```

Además de RMSE, correlación, sesgo, R² y ratio de varianzas, cada época mide
el **centelleo**: la varianza de `mati_normal` sobre los frames utilizables
de cada bloque y spot, comparada con la varianza de las predicciones en esos
frames (`scintillation` en `history.json` y `test.json`; se omiten pares
bloque-spot con menos de `--min-scintillation-frames` o varianza objetivo
≤ 1e-8). Se reportan RMSE, sesgo, R², correlación y error relativo sobre
los pares retenidos. El error relativo medio puede estar dominado por varianzas
objetivo pequeñas. `best.pt` es la época con menor
error relativo medio de centelleo en validación y `best_mse.pt` la de menor
MSE; `test.json` evalúa ambas (`test` y `test_best_mse`). El scheduler usa
el mismo error de centelleo que `best.pt`. La gráfica marca ese checkpoint
en la curva de RMSE, no necesariamente el mínimo RMSE.

Un centelleo correcto no implica una serie temporal correcta: una predicción
con la varianza adecuada pero poco correlacionada también lo cumple; revise
siempre correlación y R². La penalización puede alterar la escala o la forma
de la salida y no garantiza recuperar picos. Las métricas train mezclan
predicciones calculadas mientras cambian los pesos; validación y test usan
pesos fijos. `spectrum` informa en validación y test el error L1 integrado de
densidades espectrales de Welch (ventana Hann de 256 frames, 50 % de solape),
dividido por la potencia objetivo total de los tramos incluidos. Solo incluye
tramos contiguos utilizables de al menos 256 frames, sin interpolar huecos;
se excluyen tramos de potencia objetivo ≤ 1e-8. Es una comparación agregada,
no una garantía de reconstrucción por banda. La normalización de etiquetas
usa la media del bloque completo y la alineación se ajustó con etiquetas,
incluidas grabaciones de test: esto no demuestra inferencia causal ni test
plenamente independiente. Compare con `--variance-weight 0` y con M0 en los
mismos folds.

#### Entrenamiento K-fold con Rust y Burn

El ejecutable también admite el dataset completo, sin cargar todos los shards
en memoria. Primero convierte los shards `.pt` a un formato binario local;
la salida debe estar vacía y no modifica los archivos originales:

```bash
OMP_NUM_THREADS=1 python scripts/prepare_flux_burn_shards.py \
  --shard-manifest data/processed/flujo_frames_shards/manifest.json \
  --out-root data/processed/flujo_frames_burn_shards
```

Para CUDA 13.5 puede compilar y ejecutar desde la raíz del proyecto:

```bash
CUDARC_CUDA_VERSION=13040 CUDA_HOME=/usr/local/cuda \
  CARGO_BUILD_JOBS=1 CARGO_PROFILE_DEV_DEBUG=0 \
  cargo rustc --manifest-path rust/flux-burn/Cargo.toml --features cuda \
  --bin flux-burn -- -C link-arg=-fuse-ld=lld

LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  rust/flux-burn/target/debug/flux-burn kfold \
  data/processed/flujo_frames_burn_shards/manifest.json \
  experiments/runs/flujo_frames_burn_kfold 40 8 cuda
```

La carpeta de salida debe estar vacía o no existir. Los últimos argumentos
son épocas, tamaño de batch y backend. El renderer de Burn muestra la TUI
con progreso y MSE al ejecutarse en una terminal; con salida redirigida usa
el renderer CLI. Se entrena un modelo por grabación: test usa la variante
original de la grabación excluida, validación los bloques `valid` de las
demás y train sus bloques restantes con ambas variantes. Se mezclan los
shards y se agrupan secuencias de longitudes similares durante train.

Cada `fold_N` guarda `config.json`, `history.jsonl`, `best.mpk` y `test.json`;
`summary.json` se actualiza al terminar cada fold. **No hay reanudación
automática**: si se interrumpe, quedan resultados parciales y debe iniciarse
otra ejecución en una carpeta vacía. El batch 8 es conservador, no garantiza
que quepa en GPU para todas las ventanas. Las GRU de Burn ejecutan los pasos
secuencialmente y la ejecución completa puede ser mucho más lenta que
PyTorch/cuDNN; no se ha medido el tiempo del dataset completo. Evite compartir
GPU y memoria con otro entrenamiento. CUDA 13.5 con bindings 13.4 es
experimental; requiere `lld` para el comando de compilación. AdamW y el modelo
son similares a PyTorch, pero el clipping de norma es **por tensor**, no global,
y la inicialización, mezcla y backend difieren. Persisten las limitaciones de
causalidad y sincronización descritas arriba.

#### Piloto acotado con Rust y Burn

Este prototipo lee una **muestra acotada** de los shards mediante una
exportación local; no modifica los shards ni lee archivos `.pt` desde Rust.
Conserva las ventanas completas, etiquetas y particiones anteriores. El
entrenamiento Burn carga esa muestra en memoria, usa dos GRU de 32 unidades
y selecciona el último estado real de cada secuencia, sin incluir padding.
Es un solo fold, no sustituye al entrenamiento K-fold de PyTorch.

```bash
python scripts/export_flux_burn.py \
  --shard-manifest data/processed/flujo_frames_shards/manifest.json \
  --heldout event_camera_20261107_055408_284787.raw \
  --out-dir experiments/runs/flujo_burn/datos --samples-per-block 4

CARGO_BUILD_JOBS=1 CARGO_PROFILE_DEV_DEBUG=0 cargo run \
  --manifest-path rust/flux-burn/Cargo.toml -- \
  experiments/runs/flujo_burn/datos experiments/runs/flujo_burn/modelo 1 8 vulkan
```

Los argumentos finales son datos, salida, épocas, batch y dispositivo
(`vulkan` para GPU discreta o `cpu` para Flex). Para usar CUDA, agregue
`--features cuda` antes de `--` y sustituya `vulkan` por `cuda`. El backend
CUDA carga el driver en tiempo de ejecución; `cudarc` detecta la versión con
`nvcc` o mediante `CUDARC_CUDA_VERSION`.

Con CUDA 13.5, la versión actual de `cudarc` no reconoce 13.5; es posible
probar experimentalmente los bindings 13.4 con las bibliotecas 13.5 usando:

```bash
CUDARC_CUDA_VERSION=13040 CARGO_BUILD_JOBS=1 CARGO_PROFILE_DEV_DEBUG=0 \
  cargo rustc --manifest-path rust/flux-burn/Cargo.toml --features cuda \
  --bin flux-burn -- -C link-arg=-fuse-ld=lld
LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  rust/flux-burn/target/debug/flux-burn \
  experiments/runs/flujo_burn/datos experiments/runs/flujo_burn/modelo_cuda 1 8 cuda
```

La compilación del ejemplo requiere `lld`, usado para limitar la memoria al
enlazar. Esta combinación no equivale a soporte oficial de CUDA 13.5. Las
carpetas de salida deben estar vacías. Guarda el mejor modelo según MSE de
validación y evalúa test.
El historial se guarda en `history.csv` y las métricas de test en `test.txt`;
los tiempos de entrenamiento incluyen inicialización y compilación de kernels.
AdamW usa tasa 0,001, epsilon 1e-8 y weight decay 0,01, como PyTorch, pero el
clipping por norma de Burn es **por tensor**, no global. La inicialización,
el orden y el backend también difieren; no son entrenamientos idénticos.
La GRU de Burn procesa los pasos secuencialmente; no se
debe asumir una aceleración. Ejecutar ambos entrenamientos simultáneamente
comparte GPU y memoria, por lo que sus tiempos no son comparables. Persisten
las limitaciones de causalidad del dataset descritas arriba.

### GRU con características espectrales

La opción `--architecture spectral-gru` concatena el estado final de la GRU
con 12 potencias espectrales y aplica una capa lineal y Softplus. Con dos capas
de 32 unidades, son **10 029 parámetros entrenables** (12 más que la GRU de
igual tamaño). La rama recurrente sigue recibiendo todos los eventos
individuales `[x_norm, y_norm, p, log_delta]`. No se añade Fourier encoding
opcional a los eventos.

El lector de eventos admite manifests ópticos `optical-centelleo-eventos-v2`
y `optical-centelleo-eventos-v3`. La definición de las etiquetas puede diferir
entre versiones: consulte `referencia` y `fotometria` en cada manifest antes
de combinar exportaciones.

En K-fold, `--max-target 2` excluye muestras utilizables con etiqueta mayor
que 2, sin modificar los archivos originales. El límite se aplica a train,
valid y test antes de contar muestras y calcular la escala de train; los
manifests de cada fold registran los conteos excluidos. Las métricas de test
solo representan el rango conservado. El umbral es una decisión de filtrado,
no una garantía de que las etiquetas restantes sean físicamente correctas.

Como el diseño no fija las bandas, se emplean seis por polaridad, ON y OFF:
`[10,20)`, `[20,40)`, `[40,80)`, `[80,160)`, `[160,320)` y `[320,500]` Hz.
Se cuentan eventos en bins de 1 ms durante cada ventana de 100 ms y se
calculan las potencias de la FFT unilateral, sin componente DC, divididas por
el cuadrado del número de bins y transformadas con `log1p`. La resolución
espectral es 10 Hz; no mide frecuencias menores. Son características de
**densidad de eventos**, no una reconstrucción de intensidad ni un espectro
óptico calibrado.

Se calculan una sola vez por muestra y se conservan en memoria durante cada
entrenamiento. Sus medias y desviaciones se obtienen exclusivamente de train
en cada fold y se guardan en el checkpoint; las bandas constantes usan escala
1. Los checkpoints espectrales no son compatibles con la cabeza de la GRU
anterior. La rama espectral solo admite ventanas completas de 100 ms.

```bash
python scripts/kfold_scintillation_events.py \
  --manifest data/processed/scintillation_events_temporal/manifest.json \
  --extra-manifests "data/centelleo dataset para test/manifest.json" \
  --out-root experiments/runs/scintillation_spectral_kfold \
  --epochs 60 --batch-size 16 --hidden-size 32 --num-layers 2 \
  --time-encoding delta --architecture spectral-gru
```

`predict_scintillation_events.py` y `evaluate_scintillation_events.py` detectan
el checkpoint espectral, calculan las mismas características y aplican la
normalización guardada. Para integración incremental puede usarse
`SpectralAccumulator` de `shebrnn.domain.scintillation_spectral`: actualizarlo
con tiempos y polaridades por bloque y llamar `features()` al final de la
ventana, en paralelo al estado de la GRU. Ambos deben reiniciarse por ROI y
ventana.

### GRU con espectro de eventos y proxy físico

`--architecture physics-spectral-gru` es una variante independiente de tres
ramas, con 10 038 parámetros entrenables para una GRU de 32 unidades y dos
capas. Concatena el estado recurrente con 21 características:

- 16 potencias: ocho bandas por polaridad, calculadas mediante DFT directa en
  los tiempos individuales a frecuencias de 10 a 500 Hz, cada 10 Hz. Las
  bandas son `[10,20)`, `[20,30)`, `[30,40)`, `[40,60)`, `[60,90)`,
  `[90,150)`, `[150,260)` y `[260,500]` Hz. Se aplica `log1p` a cada potencia.
- Entropía normalizada y centroide dividido por 500 Hz, para ON y OFF. Se
  consideran nulas las potencias totales por debajo de `1e-24` de la potencia
  de referencia `(n_eventos / 100)^2`, para evitar amplificar ruido numérico.
- `log1p(Var(L))`, con `L` igual al balance acumulado ON−OFF en bins de 1 ms.
  La constante de contraste se fija arbitrariamente en `C=1`: es un **proxy no
  calibrado**, no intensidad reconstruida ni un índice de centelleo físico.

Las características se estandarizan usando únicamente train, y la
normalización se guarda en el checkpoint. `PhysicsSpectralAccumulator` permite
acumular DFT y conteos por bloques sin guardar todos los eventos; debe
reiniciarse junto con la GRU para cada ROI y ventana completa de 100 ms. La
cabeza es lineal + Softplus; no se añade una pérdida física. Una mejora de
precisión solo puede establecerse mediante entrenamiento y evaluación.

```bash
python scripts/kfold_scintillation_events.py \
  --manifest data/processed/scintillation_events_temporal/manifest.json \
  --extra-manifests "data/centelleo dataset para test/manifest.json" \
  --out-root experiments/runs/scintillation_physics_spectral_kfold \
  --epochs 60 --batch-size 16 --hidden-size 32 --num-layers 2 \
  --time-encoding delta --architecture physics-spectral-gru
```

### Variante anterior con bins

`ScintillationGRU` estima un valor no negativo por ventana, sin reconstruir la
intensidad. Es un modelo nuevo: **no está entrenado** ni utiliza los pesos de
la GRU de centroides. Divide la ventana en bins de 10 ms y resume en cada uno
los conteos por polaridad, media y desviación espacial, y duración del bin.
Incluye todos los eventos, sin límite de 512; no conserva el orden ni los
tiempos individuales dentro de cada bin. Una ventana de 1 s genera 100 bins.

El dataset debe tener un `manifest.json` de este formato; las rutas de shards
son relativas al directorio del manifest:

```json
{
  "schema": "scintillation-event-windows-v1",
  "bin_us": 10000,
  "xy_scale_px": 25.0,
  "shards": [
    {"split": "train", "path": "train.pt"},
    {"split": "valid", "path": "valid.pt"},
    {"split": "test", "path": "test.pt"}
  ]
}
```

Cada shard es un `torch.save({"samples": [...]}, path)` con una lista de
diccionarios. Cada muestra debe tener:

- `events`: tensor `[N, 4]` con `[x_px, y_px, polaridad, tiempo_us]`; coordenadas
  locales de la subapertura, polaridad `-1` o `+1`, y tiempo relativo al inicio
  en `[0, duration_us)`. Puede haber cero eventos.
- `duration_us`: duración positiva de la ventana.
- `target`: índice no negativo calculado como `var(I) / media(I)^2` a partir de
  la intensidad integrada del spot en **ese mismo intervalo**, con mediciones
  sincronizadas. No calcular labels cuando la media es cero o no es fiable.
- `recording_id`: identificador de la grabación física. Las grabaciones no
  deben compartirse entre train, valid y test; el entrenamiento lo comprueba.

Para entrenar cuando el dataset esté disponible:

```bash
python scripts/train_scintillation.py \
  --manifest data/processed/scintillation/manifest.json \
  --out-root experiments/runs/scintillation_gru \
  --epochs 30 --batch-size 32 --hidden-size 32 --learning-rate 0.001

python scripts/predict_scintillation.py \
  --checkpoint experiments/runs/scintillation_gru/scintillation_epoch_EPOCA.pt \
  --window ventana.pt
```

`ventana.pt` contiene al menos `events` y `duration_us` con el mismo formato.
Elegir la época por `valid_mse` en `history.json`. El modelo admite duraciones
menores, pero entrenarlo solo con ventanas de 1 s **no garantiza** precisión en
ellas: generar labels y evaluar por separado cada duración deseada y, si es
necesario, entrenar con ventanas de distintas duraciones. La duración del
intervalo cambia también el valor estadístico del índice. Una duración menor a
10 ms cabe en un bin, pero no conserva variación temporal dentro de ese bin.

Los conteos de eventos también pueden responder al movimiento del spot, ruido y
umbrales del sensor. La definición de intensidad (fondo, saturación, ganancia,
cadencia de cámara) debe mantenerse consistente; la identifiabilidad y la
precisión requieren evaluación con datos reales y grabaciones independientes.

### Dataset óptico de 100 ms

Las exportaciones `.npz` de `data/centelleo dataset` pueden convertirse con:

```bash
python scripts/prepare_scintillation_optical.py \
  --manifests "data/centelleo dataset/centelleo_100000us_221550f763ed47d5adc1b530cc5f134b/manifest.json" \
    "data/centelleo dataset/centelleo_100000us_cc25b625ea5e428fa4db2e62f72f1957/manifest.json" \
    "data/centelleo dataset/centelleo_100000us_3e897086c0ae466ba64b11e2e3dbb755/manifest.json" \
    "data/centelleo dataset/centelleo_100000us_3ae7ead852ad4367a202f879cb081cbe/manifest.json" \
  --valid-recordings event_camera_20261123_235009_345470.raw \
  --test-recordings event_camera_20261125_215230_294259.raw \
  --out-root data/processed/scintillation_optical
```

La carpeta de salida debe ser nueva. Las grabaciones g2, g6 y g8 se asignan
íntegramente a train, valid y test respectivamente. Se conservan todas las
muestras marcadas utilizables de todas las variantes, que pueden repetir labels.
Para evitar que las coordenadas RAW absolutas identifiquen la posición del
sensor, el origen espacial de cada ventana es la media de sus propios eventos;
se conserva la variación entre bins. Los shards guardan los bins precomputados
y metadatos de fuente, ventana y subapertura, no los eventos individuales.

El label es `sigma2_normal`, estimado experimentalmente mediante
autocovarianza extrapolada, no la varianza bruta. Se excluyen únicamente las
muestras marcadas no utilizables en la exportación; g8 tiene un alto porcentaje
de etiquetas rechazadas. La sincronización usa FPS nominal. Los labels se
escalan por la media de train para optimizar, y las predicciones y métricas se
devuelven en unidades originales. Como solo hay tres grabaciones y las
distribuciones difieren, esta partición mide generalización hacia grabaciones
distintas, pero por sí sola no caracteriza todos los escenarios.

```bash
python scripts/train_scintillation.py \
  --manifest data/processed/scintillation_optical/manifest.json \
  --out-root experiments/runs/scintillation_optical \
  --epochs 30 --batch-size 256 --hidden-size 32 --learning-rate 0.001

# Elegir EPOCA por el menor valid_mse, sin usar test para seleccionarla.
python scripts/evaluate_scintillation.py \
  --manifest data/processed/scintillation_optical/manifest.json \
  --checkpoint experiments/runs/scintillation_optical/scintillation_epoch_EPOCA.pt \
  --split test --output experiments/runs/scintillation_optical/test.json
```

La evaluación informa RMSE, MAE, sesgo y RMSE de predecir la media de train,
global y por variante. Para `predict_scintillation.py`, la ventana de este
modelo debe contener coordenadas RAW, polaridades -1/+1 y tiempos relativos:
el centro de eventos y la escala de salida se aplican automáticamente.
Durante el entrenamiento `loss_curve.png` se actualiza al finalizar cada época
y muestra el MSE de entrenamiento y validación en paneles separados. Para
generar la gráfica de una corrida anterior:

```bash
python scripts/plot_scintillation_history.py \
  --history experiments/runs/scintillation_optical/history.json \
  --output experiments/runs/scintillation_optical/loss_curve.png
```

---

# Entrenar SHEBRNN en arcosegundos

Desde la raíz del proyecto, con el entorno `opticals`:

```bash
conda activate opticals
python scripts/preprocess.py --target-unit arcsec --out-root data/processed/SHEBRNN_PT_slopes_arcsec
MPLBACKEND=Agg python scripts/train.py --manifest data/processed/SHEBRNN_PT_slopes_arcsec/manifest.json --out-root experiments/runs/shebrnn_slopes_arcsec
```

El precomputado resta la referencia a las coordenadas locales y convierte tanto
las entradas X/Y como los centroides objetivo a ángulos:
`angulo_arcsec = (posicion_px - referencia_px) * arcsec_por_pixel`.
Para el montaje del paper, `1 px de eventos = 5 urad = 1.031324031235 arcsec`.
La pendiente local es aproximadamente el ángulo en radianes bajo la aproximación
paraxial; su expresión en arcsec usa la misma calibración óptica. El entrenamiento lee esas etiquetas sin convertirlas otra vez. Por defecto,
normaliza la salida dividiendo por un radio de spot de 25 px (`--spot-radius`
permite ajustarlo), usa `dt` lineal como fracción de la ventana y convierte las
predicciones de vuelta a unidades físicas para evaluar. El modelo por defecto
es una GRU bidireccional de una capa y 128 unidades ocultas. Los parámetros de
entrenamiento siguen el script original: AdamW (lr 0.03, weight decay 1e-4),
batch 256, 20 épocas y ExponentialLR con gamma 0.75. En CUDA se activa AMP.
Se puede cambiar la duración y el batch con `--epochs` y `--batch-size`.

Los shards actuales conservan su límite precomputado de 512 o 1024 eventos;
no se regeneran para el máximo original de 10 000, que aumentaría mucho el
almacenamiento. El modo predeterminado usa una normalización distinta del
helper del paper; para la aproximación en píxeles consulta `--paper-mode`.

Los directorios de salida deben estar vacíos para no sobrescribir resultados.
Los shards `data/processed/SHEBRNN_PT` y los checkpoints anteriores en píxeles no se modifican.
Sin `--target-unit arcsec`, el precomputado sigue generando etiquetas en píxeles.
Los manifests nuevos reservan `Dataset08,11,26,34` para test y mantienen
`Dataset02,03,04,06,25,28,32,35` para validación. Los manifests antiguos pueden
no tener split de test; revisa `manifest.json` antes de evaluar generalización.

Para evaluar un nuevo checkpoint con etiquetas angulares:

```bash
python scripts/evaluate.py --manifest data/processed/SHEBRNN_PT_slopes_arcsec/manifest.json --checkpoint experiments/runs/shebrnn_slopes_arcsec/shebrnn_epoch_100.pt --dataset 4 --subaperture 1
```

Para ver también la nube de eventos con las etiquetas y la GRU en arcosegundos:

```bash
CUDA_VISIBLE_DEVICES="" python scripts/plot_mat.py data/raw/Data_DISTRIBUTE/Dataset04/Formatted_Dataset04_Subaperture01_DISTRIBUTE.mat --inicio 0 --fin 0.1 --unidad arcsec --rnn experiments/runs/shebrnn_slopes_arcsec/shebrnn_epoch_2.pt
```

Reemplaza el checkpoint por una época ya guardada. `CUDA_VISIBLE_DEVICES=""` usa
CPU para no ocupar la GPU durante el entrenamiento. Los dos paneles muestran
los eventos en scatter azul, las etiquetas en naranja y la GRU en violeta.
Agrega `--guardar comparacion_arcsec.png` para guardar sin abrir una ventana.
El gráfico no se actualiza en vivo.

`scripts/plot_mat.py` reconoce la escala del checkpoint y convierte todas las
coordenadas a la unidad elegida con `--unidad pixel` (por defecto) o `--unidad arcsec`.

## Referencia, centroides y pendientes angulares

El código original de la GRU normaliza las etiquetas de salida por `spot_radius`;
esta implementación lo aproxima con `--spot-radius 25`. Esto no divide las
coordenadas de entrada por 25. Con `--target-unit arcsec`, los nuevos shards
guardan `normalize_xy: false` e `input_xy_unit: arcsec`.
Las coordenadas de cada evento representan posiciones angulares respecto a la
referencia; solo el centroide objetivo representa una estimación de pendiente.
No cambia la normalización temporal de `dt`.

Los `.mat` de `data/raw/Data_DISTRIBUTE` ya contienen eventos centrados en `[-25, 24]`.
La referencia por defecto es `(0, 0)` local: no se resta de nuevo
`subap_center_x/y`, ni se resta 25. Para otra referencia conocida usa `--ref-x`
y `--ref-y` en píxeles locales. El cero geométrico no sustituye una calibración
de frente plano si necesitas inclinaciones absolutas.

Para inferir con la GRU nueva de 20 ms **sin dividir las coordenadas de entrada
por 25 ni multiplicar la salida por 25**, consulta `exports/gru_20ms_pixeles_directos/`.
Su checkpoint incorpora la escala de salida en la capa final y es solo para
inferencia; proviene del entrenamiento original con labels normalizados.

Para ver la referencia y la conversión, sin entrenar:

```bash
python scripts/plot_mat.py data/raw/Data_DISTRIBUTE/Dataset04/Formatted_Dataset04_Subaperture01_DISTRIBUTE.mat --inicio 0 --fin 0.1 --ver-referencia
```

La columna izquierda reconstruye índices del recorte (`local + 25`) y marca
la referencia. La derecha resta esa referencia y muestra la nube de eventos y
la pendiente del centroide en arcsec, con cero angular marcado. `--guardar`
permite guardar la figura. Con `--rnn` se puede agregar un checkpoint existente.

`--input-unit pixel` permite generar explícitamente entradas en píxeles si se
requieren. `--arcsec-per-pixel` configura la calibración angular en precomputado
y visualización; el valor del paper no se debe asumir para otras cámaras.
Los checkpoints nuevos guardan las unidades, la referencia y la calibración.
El visualizador mantiene compatibilidad con los modelos antiguos (entradas en
píxeles con o sin `/25`); `scripts/evaluate.py` rechaza geometría de entrada incompatible.

Debes volver a precomputar y entrenar para obtener un modelo con entradas
angulares. Los shards anteriores con etiquetas en arcsec pero entradas en
píxeles no se modifican ni deben mezclarse con los nuevos. No se garantiza
transferencia entre cámaras solo por compartir unidades angulares.

# Visualizar eventos y etiquetas de un `.mat`

## Ejemplo de caída por subventanas

Este ejemplo toma los 20 ms anteriores al frame 11, los divide en diez
subventanas temporales de 2 ms y selecciona eventos por separado para cada
polaridad. El redondeo puede afectar la proporción, especialmente cuando
quedan pocos eventos; se usa redondeo aleatorio para mantener el porcentaje
solicitado en promedio. Solo genera una figura: no modifica los datos ni cambia
la reducción usada en el entrenamiento o en evaluaciones anteriores.

Abre la ventana Qt con los centroides de la cámara normal:

```bash
python scripts/plot_subwindow_drop.py \
  data/raw/Data_DISTRIBUTE/Dataset08/Formatted_Dataset08_Subaperture01_DISTRIBUTE.mat \
  --perdida 0.675 --labels
```

Sin `--labels` se muestran solo los eventos. `--guardar archivo.png` guarda la
figura en lugar de abrir Qt. `--frame`, `--ventana-ms`, `--perdida` y `--semilla`
permiten cambiar el ejemplo.

Para comparar en el instante final una GRU de 10 ms y ambos AR reiniciados por
ventana (con parámetros calibrados en entrenamiento):

```bash
python scripts/plot_subwindow_drop.py \
  data/raw/Data_DISTRIBUTE/Dataset08/Formatted_Dataset08_Subaperture01_DISTRIBUTE.mat \
  --frame 8 --ventana-ms 10 --perdida 0.985 --labels \
  --rnn experiments/runs/shebrnn_original_context_10ms/shebrnn_epoch_19.pt \
  --ar-params experiments/runs/parametros_ar_10ms_ventanas.json
```

La GRU anterior de 10 ms no es la nueva red entrenada para ventanas de 20 ms.
Las marcas son estimaciones al final de una sola ventana, no curvas de
predicción continua. En una ventana sin positivos, el AR normal y la mezcla
con mediana positiva no producen estimación.

Para ver diez labels consecutivos y una estimación por frame, cada una con su
propia ventana de 10 ms y su propia reducción:

```bash
python scripts/plot_multiple_labels.py \
  data/raw/Data_DISTRIBUTE/Dataset08/Formatted_Dataset08_Subaperture01_DISTRIBUTE.mat \
  --rnn experiments/runs/shebrnn_original_context_10ms/shebrnn_epoch_19.pt \
  --ar-params experiments/runs/parametros_ar_10ms_ventanas.json --perdida 0.985
```

Los eventos originales aparecen en gris solo como referencia; la red y los AR
usan los eventos conservados de cada ventana. Las líneas unen predicciones en
frames y no representan predicciones intermedias. Las ventanas sin eventos
positivos no tienen estimación AR; la GRU usa una secuencia nula si está vacía.
`--frame-inicial`, `--cantidad`, `--semilla` y `--guardar` cambian el ejemplo.

Para ver 100 ms sin pérdida simulada, con estimaciones cada 1 ms:

```bash
python scripts/plot_100ms.py \
  data/raw/Data_DISTRIBUTE/Dataset08/Formatted_Dataset08_Subaperture01_DISTRIBUTE.mat
```

La GRU de 20 ms y ambos AR usan en cada consulta los últimos 20 ms y hasta
1024 eventos; los AR se reinician en cada ventana. Se muestran también los
labels reales, que no necesariamente coinciden con la malla de 1 ms. Usa
`--inicio-ms` para cambiar el inicio respecto al primer frame y `--guardar`
para guardar un PNG en vez de abrir Qt.

Para comparar pérdidas de 0%, 50% y 98.5% en paneles separados, agrega
`--perdidas 0 50 98.5`. En cada consulta se reduce la ventana independientemente
en diez subventanas temporales y por polaridad, y los tres modelos reciben los
mismos eventos conservados. Los puntos grises son **eventos originales**, solo
como referencia: no representan una única máscara de eventos retenidos.
`--semilla` controla la selección. El AR aparece con huecos si no hay eventos
positivos; la GRU recibe una secuencia nula si la ventana queda vacía.

## Comparar AR con equilibrio espacial

`scripts/compare_ar_balance.py` compara en test el AR original (eventos positivos)
con un AR de ambas polaridades combinado con la mediana de las posiciones
positivas en los últimos 20 ms. El peso de la mediana, alpha y offset se
ajustan con labels de los MAT de entrenamiento indicados, nunca con test.
El AR original se calibra para reproducir los valores AR guardados en el primer
MAT de entrenamiento. Ambos se consultan en `frame + 3500 us`, siguiendo la
alineación del baseline existente.

La métrica de equilibrio es la media de
`abs((positivos_debajo + positivos_iguales/2) / positivos_totales - 0.5)`.
Se calcula por eje y ventana respecto de cada estimación; cero es equilibrio.
Excluye ventanas sin eventos positivos e informa su cobertura. La mediana
promueve el equilibrio, pero la mezcla con AR y el offset no lo garantizan.

Para las pruebas con pérdida se usa un único flujo por grabación, compartido por
ambos AR: bloques temporales fijos de 20 ms desde el primer frame menos 20 ms,
cada uno dividido en diez intervalos de 2 ms, con muestreo independiente por
polaridad y redondeo aleatorio. Es distinto de reducir por separado cada
ventana móvil solapada; hacerlo produciría flujos inconsistentes para el estado
AR continuo. Los archivos JSON y CSV de salida no deben existir previamente.

```bash
MPLBACKEND=Agg python scripts/compare_ar_balance.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_20ms/manifest.json \
  --calibration data/raw/Data_DISTRIBUTE/Dataset01/Formatted_Dataset01_Subaperture01_DISTRIBUTE.mat \
  --output experiments/runs/ar_balance_test.json
```

Para reducir cada ventana móvil de forma independiente, usar
`scripts/compare_ar_windows.py` con los mismos argumentos. Recorta a `max_events`
antes de dividir cada ventana en diez intervalos y reducir por polaridad;
ambos AR reciben la misma ventana reducida. Al no existir un flujo consistente
entre ventanas solapadas, cada AR se reinicia con su primer evento elegible
(positivo para el original, cualquiera para el personalizado). Los parámetros
de ambos se ajustan sobre los labels de entrenamiento en las tres densidades.
Las ventanas sin positivos se excluyen de la comparación y se informa la
cobertura; esto puede ser frecuente con pérdida extrema. Por la inicialización
y la cobertura, los resultados no son directamente comparables con el AR
continuo anterior.

## Retomar entrenamiento

`scripts/train.py --resume checkpoint.pt` restaura pesos, optimizador (incluido
momentum), scheduler e historial, y empieza en la siguiente época guardada.
Usa el mismo manifest y una carpeta de salida nueva y vacía para conservar la
corrida anterior:

```bash
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy/manifest.json \
  --resume experiments/runs/shebrnn_pixel_rawxy/shebrnn_epoch_40.pt \
  --out-root experiments/runs/shebrnn_pixel_rawxy_resumed \
  --epochs 110
```

Reemplaza `40` por la última época completa. `--epochs` indica la época final
total, no el número de épocas adicionales. El checkpoint se guarda al terminar
entrenamiento y validación de cada época: si interrumpes a mitad de una, ese
progreso se pierde. El orden aleatorio de datos no se restaura, por lo que la
continuación no es idéntica bit a bit a una corrida sin interrupciones.

## Entrenar con menor densidad de eventos

Para mezclar los shards originales de 10 ms con `train2`, `valid2`, `test2`
y `manifest2.json` del mismo directorio, sin reducir la densidad:

```bash
python scripts/mix_datasets.py \
  --out-root data/processed/SHEBRNN_PT_pixel_rawxy_10ms_mixed

MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_10ms_mixed/manifest.json \
  --out-root experiments/runs/gru_10ms_512_mixed \
  --hidden-size 32 --unidirectional --disable-output-normalization \
  --dt-encoding linear --epochs 20 --batch-size 256 --num-workers 2
```

La mezcla contiene todas las ventanas locales y una muestra sin reemplazo del
original, proporcional por shard, con proporción 50/50 en cada split y shard
resultante. Conserva las particiones, comprueba que las historias locales no se
solapen entre splits y distingue los IDs de ambos orígenes. Recorta únicamente
al máximo común de 512 eventos recientes, en ventanas de 10 ms; no elimina
eventos aleatoriamente ni divide coordenadas o labels por 25. Los labels locales
son pseudo-ground-truth de cámara normal proyectado a EVT. Los splits locales
son temporales dentro de las mismas grabaciones, no grabaciones independientes.
Las carpetas de salida deben ser nuevas.

Para usar **todas** las ventanas disponibles, sin balancear 50/50:

```bash
python scripts/mix_all_datasets.py \
  --out-root data/processed/SHEBRNN_PT_pixel_rawxy_10ms_full_mix
```

Genera dos manifests: `full/manifest.json` incluye todos los ejemplos de ambos
orígenes sin realinear labels; `aligned/manifest.json` utiliza todos los
originales y los locales con soporte para la realineación estimada, excluyendo
solo bordes sin label válido dentro del mismo split. Comparten shards originales
para evitar duplicar archivos. No hay muestreo ni pérdida aleatoria; se conservan
los últimos 512 eventos de cada ventana. Se mantienen los splits y los IDs de
origen. Los shards y las muestras dentro de cada shard se barajan durante el
entrenamiento, pero los minibatches no son necesariamente balanceados y los
datos originales predominan en proporción a su tamaño.

Para entrenar con la variante realineada, sin reducción de densidad:

```bash
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_10ms_full_mix/aligned/manifest.json \
  --out-root experiments/runs/gru_10ms_512_full_mix_aligned \
  --hidden-size 32 --unidirectional --disable-output-normalization \
  --dt-encoding linear --epochs 40 --batch-size 256 --num-workers 2
```

Para entrenar solo con las ventanas locales realineadas, sin copiar los shards:

```bash
python scripts/create_local_manifest.py \
  --output data/processed/SHEBRNN_PT_pixel_rawxy_10ms_full_mix/local_only/manifest.json
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_10ms_full_mix/local_only/manifest.json \
  --out-root experiments/runs/gru_10ms_512_local_only \
  --hidden-size 32 --unidirectional --disable-output-normalization \
  --dt-encoding linear --epochs 30 --batch-size 256 --num-workers 2
```

Los splits locales siguen siendo segmentos de las mismas dos grabaciones.
En entrenamiento se descartan los últimos batches incompletos, igual que en el
entrenamiento de referencia; las ventanas no se modifican.

Para entrenar model2 con `data/external/training new` y `data/external/trainN`:

```bash
python scripts/combine_external_datasets.py \
  --manifests "data/external/training new/manifest.json" data/external/trainN/manifest.json \
  --output data/processed/external_combined/manifest.json

MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/external_combined/manifest.json \
  --out-root experiments/runs/gru_external_combined \
  --hidden-size 32 --unidirectional --disable-output-normalization \
  --dt-encoding linear --epochs 30 --batch-size 256 --num-workers 2 --keep-last-batch
```

El manifest referencia los shards originales sin copiarlos: si se mueven las
carpetas, debe generarse de nuevo. Conserva todos los ejemplos y los splits,
sin balanceo, reducción de eventos ni realineación adicional. Las identidades
son `(source_id, dataset_id)` porque los IDs se repiten entre carpetas.
`--keep-last-batch` evita descartar los lotes incompletos de cada worker.
El auditor verifica que las historias de eventos no se solapen entre splits;
estos siguen siendo segmentos de las mismas grabaciones. Los labels son
pseudo-ground-truth y algunas exportaciones tienen centrado distinto. Las
escalas angulares por píxel difieren; entrenar y evaluar aquí en píxeles.

Elegir la época mediante `shebrnn_loss_history.json` (menor `valid_loss`),
sin usar test para seleccionarla. Para evaluar, sustituir `EPOCA`:

```bash
python scripts/evaluate_external_combined.py \
  --manifest data/processed/external_combined/manifest.json \
  --checkpoint experiments/runs/gru_external_combined/shebrnn_epoch_EPOCA.pt \
  --split test --output experiments/runs/gru_external_combined/test.json
```

El JSON informa errores globales y por carpeta y el CSV conserva fuente, ID,
tiempo, labels y predicciones.

Para comparar la GRU con AR normal por ventana y AR con corrección de mediana:

```bash
python scripts/evaluate_external_ar.py \
  --manifest data/processed/external_all/manifest.json \
  --checkpoint experiments/runs/gru_finetune_var1600/shebrnn_epoch_2.pt \
  --output-dir experiments/runs/gru_finetune_var1600/ar_comparison_nuevo
```

Los parámetros de ambos AR se ajustan usando únicamente validación. Cada AR se
reinicia en cada ventana de 10 ms y utiliza como máximo los 512 eventos
disponibles: el normal usa eventos positivos y el otro ambas polaridades y una
mediana de positivos. Se evalúan los tres métodos en las mismas ventanas con al
menos un evento positivo; el JSON informa las ventanas excluidas, error,
varianza centrada por exportación y correlación. No equivale al AR continuo.

Para ajustar el checkpoint original preentrenado en Data_DISTRIBUTE con las
grabaciones externas:

```bash
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/external_all/manifest.json \
  --finetune-from data/red_original/shebrnn_epoch_110.pt \
  --finetune-source-manifest data/processed/SHEBRNN_PT/manifest.json \
  --out-root experiments/runs/gru_external_finetune \
  --hidden-size 32 --unidirectional --disable-output-normalization \
  --dt-encoding log --learning-rate 0.001 --lr-gamma 0.9 \
  --epochs 20 --batch-size 256 --num-workers 2 --keep-last-batch
```

El checkpoint antiguo no guarda su preprocesamiento; el manifest de origen lo
documenta. Se confirmó con su validación histórica. Sus entradas X/Y estaban
divididas por 25 y las externas están en píxeles: la primera matriz de la GRU
se ajusta para preservar sus predicciones iniciales. Se conservan el dt
logarítmico y la salida en píxeles, pero se reinician optimizador e historial.
El entrenamiento usa todas las ventanas de `external_all/train`, valida con
g15 y deja g20 para test. Elige la época por `valid_loss` y evalúa con
`scripts/evaluate_external_combined.py`; las limitaciones de centrado y
duplicación descritas para `external_all` también aplican aquí.

Para experimentar con mayor variación, se puede continuar desde el fine-tuning
con una pérdida adicional sobre la desviación estándar de las predicciones y
labels, centrada por exportación y subapertura dentro de cada batch:

```bash
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/external_all/manifest.json \
  --finetune-from experiments/runs/gru_external_finetune/shebrnn_epoch_7.pt \
  --finetune-source-manifest data/processed/external_all/manifest.json \
  --out-root experiments/runs/gru_finetune_variacion_nuevo \
  --hidden-size 32 --unidirectional --disable-output-normalization \
  --dt-encoding log --learning-rate 0.0002 --lr-gamma 0.9 --variance-weight 1 \
  --epochs 10 --batch-size 256 --num-workers 2 --keep-last-batch

python scripts/evaluate_external_combined.py \
  --manifest data/processed/external_all/manifest.json \
  --checkpoint experiments/runs/gru_finetune_variacion_nuevo/shebrnn_epoch_EPOCA.pt \
  --split valid --output experiments/runs/gru_finetune_variacion_nuevo/valid.json
python scripts/analyze_external_variance.py \
  --csv experiments/runs/gru_finetune_variacion_nuevo/valid.csv \
  --output experiments/runs/gru_finetune_variacion_nuevo/valid_variance.json
```

La pérdida de entrenamiento es MSE más `variance-weight` veces el error
cuadrático entre desviaciones estándar. La validación sigue midiendo MSE; el
análisis informa varianza centrada por exportación, correlación y RMSE. Una
varianza mayor no garantiza mejores predicciones: seleccionar usando validación
y comprobar el error y la correlación. Al reanudar, especificar el mismo
`--variance-weight`.

Para combinar también las siete carpetas de `data/external/train`, reservando
grabaciones completas para validación y test:

```bash
python scripts/combine_external_datasets.py \
  --manifests "data/external/training new/manifest.json" data/external/trainN/manifest.json \
    data/external/train/g3/manifest.json "data/external/train/g3 filtrado/manifest.json" \
    data/external/train/g8/manifest.json data/external/train/g15/manifest.json \
    "data/external/train/g15 filtrado/manifest.json" data/external/train/g20/manifest.json \
    "data/external/train/g20 filtrado/manifest.json" \
  --valid-recordings event_camera_20261125_232621_612220.raw \
  --test-recordings event_camera_20261126_001025_965343.raw \
  --output data/processed/external_all/manifest.json

MPLBACKEND=Agg python scripts/train.py --manifest data/processed/external_all/manifest.json \
  --out-root experiments/runs/gru_external_all --hidden-size 32 --unidirectional \
  --disable-output-normalization --dt-encoding linear --epochs 30 --batch-size 256 \
  --num-workers 2 --keep-last-batch
```

La nueva partición reasigna todos los shards por grabación: g15 a validación,
g20 a test y las otras cinco grabaciones a entrenamiento. Los splits originales
se guardan en cada entrada `original_split`. Las versiones filtradas y sin
filtrar pueden repetir ventanas, por lo que las métricas globales no representan
muestras independientes; informar también cada fuente. Algunas exportaciones
ajustan el centrado con etiquetas de su propio train original, incluidas
grabaciones ahora reservadas para evaluación: la separación de grabaciones no
garantiza independencia completa del preprocesamiento.

Para evaluar una época elegida por `valid_loss` (sustituir `EPOCA`):

```bash
python scripts/evaluate_external_combined.py --manifest data/processed/external_all/manifest.json \
  --checkpoint experiments/runs/gru_external_all/shebrnn_epoch_EPOCA.pt \
  --split test --output experiments/runs/gru_external_all/test.json
```

Para añadir a esa mezcla todos los shards preprocesados de `Data_DISTRIBUTE`:

```bash
python scripts/combine_external_distribute.py \
  --output data/processed/external_distribute/manifest.json

MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/external_distribute/manifest.json \
  --out-root experiments/runs/gru_external_distribute \
  --hidden-size 32 --unidirectional --disable-output-normalization \
  --dt-encoding linear --epochs 30 --batch-size 256 --num-workers 2 --keep-last-batch

python scripts/evaluate_external_combined.py \
  --manifest data/processed/external_distribute/manifest.json \
  --checkpoint experiments/runs/gru_external_distribute/shebrnn_epoch_EPOCA.pt \
  --split test --output experiments/runs/gru_external_distribute/test.json
```

La mezcla referencia los shards existentes y conserva sus splits y todas sus
ventanas, sin balanceo. Data_DISTRIBUTE conserva los últimos 512 eventos del
preprocesado anterior; los externos ya estaban limitados a 512. No se añade la
fuente local antigua del manifest mixto porque comparte grabaciones con la
mezcla externa. Las escalas ópticas difieren y la fuente más grande pesa más en
la pérdida global; examinar también las métricas por fuente. Los timestamps no
están disponibles en los shards de Data_DISTRIBUTE y quedan vacíos en el CSV.

Para entrenar una GRU con el preprocesamiento y el aumento del helper del
paper, sobre el mismo dataset completo realineado y sin denoiser:

```bash
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_10ms_full_mix/aligned/manifest.json \
  --out-root experiments/runs/gru_paper_10ms_512_full_mix_aligned \
  --paper-mode --hidden-size 128 --epochs 20 --batch-size 256 --num-workers 2
```

El modo usa una GRU unidireccional, estado inicial normal aleatorio con
desviación 0,1 incluso en evaluación, dt en milisegundos y radio fijo 9,2988 px
para normalizar entradas y salidas al evaluar. En entrenamiento aplica la
traslación entera y el radio óptico aleatorio del helper a entradas y labels.
No añade reducción aleatoria de eventos ni clipping de gradiente. Los
checkpoints incorporan el preprocesamiento necesario para inferencia; por el
estado aleatorio, predicciones y métricas pueden variar entre ejecuciones.
Solo acepta manifests de píxeles locales sin normalizar.
La dimensión del estado inicial se ajusta al tamaño del batch; el helper
facilitado usaba `x.shape[0]` pese a que sus entradas tenían el tiempo primero.

Esta ejecución sigue limitada a los 512 eventos ya guardados en cada ventana de
10 ms, y reconstruye dt desde valores cuantizados; no recupera los hasta 10 000
eventos del paper ni garantiza su reproducción exacta. Para inferencia fuera de
este repositorio hay que aplicar las mismas normalizaciones.

Para comparar la época 26 con AR normal, AR con mediana y AR con cruce:

```bash
python scripts/evaluate_mixed_test.py \
  --output experiments/runs/gru_10ms_512_mixed/test_epoch26_ar_comparison.json
```

Evalúa únicamente test, sin caída simulada y sin recalibrar los AR. Informa
métricas por origen y en ventanas comunes, separando la cobertura limitada del
cruce. El CSV asociado guarda labels y predicciones por ventana.
`--checkpoint`, `--manifest` y `--ar-params` permiten cambiar las entradas.

Para medir atenuación y desfase de las GRU sobre las predicciones sin filtro:

```bash
python scripts/analyze_gru_temporal.py \
  --output experiments/runs/gru_10ms_512_mixed/temporal_gru.json
```

Usa tiempos reales, centra por secuencia y mide amplitud, cambios entre frames
consecutivos y desfase por correlación hasta ±100 ms (`--max-lag-ms`).
Interpola solo labels y no atraviesa huecos. Guarda JSON y una figura de
ejemplos. Un desfase compartido puede reflejar sincronización de labels, y
una baja correlación no permite identificar un retraso fiable.

Para preparar una **copia experimental realineada**, sin modificar originales
ni entrenar:

```bash
python scripts/align_mixed_dataset.py \
  --report experiments/runs/gru_10ms_512_mixed/temporal_alignment_validated.json \
  --out-root data/processed/SHEBRNN_PT_pixel_rawxy_10ms_mixed_aligned
```

Estima un desplazamiento común por grabación usando el centro de los eventos,
independiente de las GRU. Selecciona una zona casi óptima compartida por train
y validación; rechaza candidatos inconsistentes, sin ajustar con test.
Reemplaza `label(t)` por `label(t-shift)` solo dentro del mismo export/split,
descarta bordes sin referencia y conserva el balance 50/50. Guarda los labels
anteriores en `uncorrected_y`. No constituye sincronización física certificada:
la referencia de eventos tiene su propia respuesta temporal y puede quedar
desfase residual. Las carpetas y el informe de salida deben ser nuevos.
El modelo anterior no cambia; para aprender con esta referencia se debe
entrenar una ejecución nueva:

```bash
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_10ms_mixed_aligned/manifest.json \
  --out-root experiments/runs/gru_10ms_512_mixed_aligned \
  --hidden-size 32 --unidirectional --disable-output-normalization \
  --dt-encoding linear --epochs 40 --batch-size 256 --num-workers 2
```

Para comparar la época 19 del entrenamiento completo realineado con la época 26
de la mezcla anterior sobre las mismas ventanas locales de test:

```bash
python scripts/evaluate_aligned_temporal.py \
  --output experiments/runs/gru_10ms_512_full_mix_aligned/temporal_epoch19_test.json
```

Informa sesgo, RMSE, amplitud y cambios entre frames, además de correlación
frente a labels realineados para desfases de ±100 ms. Guarda un CSV por
ventana y ejemplos gráficos; los segmentos locales de test provienen de las
mismas grabaciones que train y validación.

Si los modelos usan preprocesados distintos, `--manifest` define las entradas
del primero y `--mixed-manifest` las del segundo. El evaluador verifica que sus
ventanas locales tengan los mismos metadatos y labels antes de compararlas.
Usa `--seed` para fijar la semilla de modelos con estado inicial aleatorio;
los resultados también pueden variar con el dispositivo y el tamaño de lote.

Para diagnosticar la época 30 frente a AR en **validación local**:

```bash
python scripts/audit_peak_baseline.py \
  --output experiments/runs/gru_10ms_512_full_mix_aligned/diagnostico_peaks_validacion.json
```

El JSON incluye RMSE global y rápido, error de incrementos y desfase; el CSV
contiene las predicciones por ventana. Los umbrales de movimiento se calculan
solo con entrenamiento local y no representan toda la mezcla. Ambos modelos
se comparan sobre soporte común; se informa la cobertura individual. Los
segmentos locales no son grabaciones independientes y la alineación fue
estimada usando entrenamiento y validación. El CSV no contiene la duración
real de cada ventana: los timestamps individuales no están en estos shards.

Para probar la ablación de pérdidas sin modificar la arquitectura de model2:

```bash
for variant in M1 M2 M3 M4; do
  python scripts/train_peak_aware.py --variant "$variant" --epochs 30 \
    --out-root "experiments/runs/gru_peak_${variant}"
done
```

M1 usa MSE por vector; M2 añade ponderación, M3 pérdida de diferencias y M4
ambas. Cada variante parte de la misma semilla y usa AdamW, scheduler y clipping
como el entrenamiento base. Agrupa ocho ventanas consecutivas, con 32 grupos
por batch, sin cambiar el preprocesamiento ni añadir parámetros de inferencia.
En entrenamiento se desplaza el inicio de los grupos entre épocas cuando hay
restos; en validación se mantienen fijos para comparar contra M0.
La mediana de intervalos y los percentiles de desplazamiento se calculan solo
en entrenamiento, con timestamps de los archivos fuente. El reporte incluye
M0 en las mismas ventanas agrupadas, métricas por origen y una selección
provisional por los umbrales de RMSE del plan. En GPU, `skipped_steps` registra
los pasos omitidos por desbordamiento de gradiente en precisión mixta.

Los grupos no atraviesan huecos, ventanas sin eventos ni límites de shard;
las ventanas vacías y los restos que no forman un grupo se contabilizan como
cobertura perdida. También se excluyen las transiciones entre grupos de las
métricas dinámicas. No se modifica el dataset ni se eliminan eventos al azar. La
selección provisional no mide recall de peaks ni latencia, y estos resultados
siguen siendo experimentales: los splits locales comparten grabaciones y su
alineación no es una sincronización física certificada.

Para comparar ambas GRU y los AR aplicando únicamente `Denoise` de Tonic:

```bash
python scripts/evaluate_tonic_denoise.py \
  --output experiments/runs/gru_10ms_512_mixed/test_tonic_denoise.json
```

Requiere Tonic (`pip install -e '.[denoise]'`). Compara sin filtro y con
`filter_time` de 100000, 10000, 1000 y 10 µs, sin eliminación aleatoria adicional.
Estos valores no garantizan porcentajes de reducción: el reporte mide los
eventos realmente eliminados. Reconstruye tiempos desde los dt cuantizados y
redondea coordenadas solo para el filtro. Se aplica a cada ventana de 10 ms,
sin memoria anterior; no equivale al filtrado continuo del sensor.

Para entrenar con ese mismo filtro de 1000 µs, primero genera una copia de
todos los splits de la mezcla completa realineada y luego entrena con ella:

```bash
python scripts/prepare_tonic_denoise.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_10ms_full_mix/aligned/manifest.json \
  --out-root data/processed/SHEBRNN_PT_pixel_rawxy_10ms_full_mix/aligned_tonic_1000us \
  --filter-time-us 1000 --workers 4
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_10ms_full_mix/aligned_tonic_1000us/manifest.json \
  --out-root experiments/runs/gru_10ms_512_full_mix_aligned_tonic_1000us \
  --hidden-size 32 --unidirectional --disable-output-normalization \
  --dt-encoding linear --epochs 40 --batch-size 256 --num-workers 2
```

Los labels, splits y muestras se conservan; las ventanas sin eventos retenidos
se representan con un evento ficticio de ceros. El manifest registra las tasas
reales de eliminación por split y origen. Se filtran ventanas ya limitadas a
512 eventos, no el flujo completo; las entradas de inferencia deben procesarse
igual. Los archivos originales no se modifican.

Para variar la densidad sin modificar los shards:

```bash
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy/manifest.json \
  --out-root experiments/runs/shebrnn_pixel_density \
  --event-dropout 0.8
```

En cada pasada se selecciona aleatoriamente el 50% de las ventanas de
entrenamiento; de cada una se elimina una fracción aleatoria entre
50% y 80% de los eventos (redondeada al entero más cercano). Las otras ventanas
permanecen sin modificar. El porcentaje de selección se puede
cambiar con `--event-drop-prob`, y el intervalo con `--event-drop-min` y
`--event-dropout`. Sin `--event-dropout`, `--event-count-range` ni
`--event-density-mix`, el aumento está desactivado.

La reducción se aplica solo al entrenamiento por defecto, como en el flujo
original, y la validación conserva las ventanas completas. Para medir también
con reducción en validación agrega `--validation-augmentation`; la semilla
(`--validation-drop-seed 42`) se reinicia en cada época.

Para usar la mezcla de densidades solicitada durante el entrenamiento:

```bash
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy/manifest.json \
  --out-root experiments/runs/shebrnn_pixel_density_mix \
  --event-density-mix --epochs 110
```

En cada pasada, cada ventana se asigna aleatoriamente a uno de tres grupos:
30% sin eliminar eventos, 50% con pérdida entre 65% y 70%, y 20% con pérdida
entre 98% y 99%. Las proporciones son aproximadas, no cuotas exactas, y la
asignación de entrenamiento cambia entre épocas. La validación permanece sin aumento salvo que agregues
`--validation-augmentation`. Esto inicia desde cero y requiere una carpeta vacía.
La fracción se redondea a eventos enteros; algunas ventanas pueden quedar vacías.

Para evaluar con la misma mezcla, usa `scripts/evaluate.py --event-density-mix` y
`--density-seed 42`. En manifests nuevos, selecciona el conjunto reservado con
`--split test`; manifests antiguos pueden no contener shards de test.

Para aplicar la mezcla por diez subventanas temporales y por polaridad, primero
genera índices exactos desde los MAT. Los shards existentes solo guardan
tiempos entre eventos, por lo que no permiten recuperar directamente el origen
temporal de la ventana. Este paso verifica posiciones, polaridades, tiempos y
longitudes contra los shards; guarda índices compactos sin modificarlos.

```bash
python scripts/prepare_subwindows.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_20ms/manifest.json \
  --out-root data/processed/SHEBRNN_PT_pixel_rawxy_20ms_subventanas
MPLBACKEND=Agg python scripts/train.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_20ms_subventanas/manifest.json \
  --out-root experiments/runs/shebrnn_20ms_subventanas \
  --event-density-mix --subwindow-density --validation-augmentation --epochs 20
```

Para reutilizar el dataset `SHEBRNN_PT_pixel_rawxy` de 10 ms y 512 eventos,
reservando los datasets 08, 11, 26 y 34 para test sin regenerar las ventanas:

```bash
python scripts/split_test.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy/manifest.json \
  --out-root data/processed/SHEBRNN_PT_pixel_rawxy_test --test-ids 8 11 26 34
python scripts/prepare_subwindows.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_test/manifest.json \
  --out-root data/processed/SHEBRNN_PT_pixel_rawxy_test_subventanas
```

Los shards que contienen solo un split se referencian desde el dataset original;
los mixtos se dividen en archivos nuevos. No borres el dataset original mientras
uses el nuevo manifest. Para entrenar sin dividir los labels por 25, usa el
manifest de subventanas junto con `--disable-output-normalization` y los flags
de mezcla y validación del comando anterior.

La selección es independiente para cada ventana, subventana y polaridad, con
redondeo aleatorio para preservar la fracción esperada cuando hay pocos eventos.
Con `scripts/compare_subwindows.py --manifest ... --baseline checkpoint_anterior
--new checkpoint_nuevo --output resultado.json` se evalúan ambos modelos en
test sobre las mismas ventanas reducidas. Opcionalmente se pueden calibrar los
dos AR con ventanas terminadas en el frame (sin el desplazamiento del AR
continuo), y compararlos en las mismas muestras de test:

```bash
MPLBACKEND=Agg python scripts/compare_ar_windows.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_20ms_subventanas/manifest.json \
  --calibration data/raw/Data_DISTRIBUTE/Dataset01/Formatted_Dataset01_Subaperture0{1,2,3,4}_DISTRIBUTE.mat \
  --query-delay-us 0 --solo-calibrar --output experiments/runs/parametros_ar_ventanas.json
MPLBACKEND=Agg python scripts/compare_subwindows.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_20ms_subventanas/manifest.json \
  --baseline experiments/runs/shebrnn_original_context_20ms/shebrnn_epoch_19.pt \
  --new experiments/runs/shebrnn_20ms_subventanas/shebrnn_epoch_19.pt \
  --ar-params experiments/runs/parametros_ar_ventanas.json --output experiments/runs/comparacion_redes_ar.json
```

La comparación con AR reiniciado solo incluye ventanas con eventos positivos;
se informa la cobertura y las redes se calculan tanto en ese subconjunto común
como en todo test. Las pruebas de AR continuo previas usan un protocolo
diferente y no son directamente comparables.
Para evaluar otras fracciones de pérdida, agrega por ejemplo `--drops 0 0.5
0.985`. La mezcla ponderada 30/50/20 solo se calcula cuando se incluyen las
condiciones originales 0, 0.675 y 0.985.

Para agrupar los errores por intervalos temporales de 100 ms por grabación,
agrega `--evaluation-window-ms 100` junto con `--ar-params`. Las predicciones se
calculan en los tiempos reales de los labels, con la ventana de entrada del
checkpoint; los intervalos se alinean al primer frame de cada grabación y el
CSV adicional `_ventanas.csv` guarda SSE, SAE y conteos de cada intervalo.
Un intervalo no necesariamente contiene exactamente diez labels, y no se
inventan labels para los huecos.

El dashboard Qt de la comparación de las dos GRU de 10 ms y ambos AR se abre con
`python scripts/dashboard.py`. Incluye el resumen, resultados por
semilla y datos por shard; `--informe` permite elegir otro JSON compatible y su
CSV, y `--guardar resumen.png` guarda el resumen sin abrir Qt.

Para probar calibración AR sin labels mediante una referencia de mínima densidad:

```bash
python scripts/test_min_density_ar.py --output experiments/runs/ar_min_densidad.json
```

La referencia se busca por eje entre los cuartiles de eventos positivos, sobre
un histograma suavizado de ambas polaridades; requiere al menos dos positivos.
Los parámetros se ajustan contra esa referencia en cuatro subaperturas de
Dataset01, sin leer sus labels. Se evalúa en cuatro subaperturas de Dataset08
y se comparan los métodos en el subconjunto común, con pérdidas de 0%, 50% y
98.5%. El JSON informa RMSE/MAE y cobertura; el CSV `_100ms.csv` contiene
conteos, SSE y SAE por intervalo temporal. Los AR de comparación usan
parámetros calibrados previamente con labels, no son calibraciones ciegas.

Como alternativa, `python scripts/test_polarity_transition_ar.py --output
experiments/runs/ar_cruce_polaridades.json` busca por eje el cruce entre
densidades suavizadas de polaridades opuestas, entre sus picos. Se compara el
cruce y una mezcla con AR (parámetros fijos, sin ajustar con labels) contra
los AR calibrados previamente. No estima si falta una polaridad o si los picos
coinciden; la cobertura se informa sobre el subconjunto común.

La alternativa `python scripts/test_variance_transition_ar.py --output
experiments/runs/ar_cruce_varianza.json` representa cada polaridad mediante una
gaussiana centrada en su mediana, con varianza muestral y amplitud proporcional
al número de eventos. Usa sigma mínimo de 1 px y busca el cruce entre medianas.
Requiere dos eventos de cada polaridad y cruces válidos en ambos ejes. Se
compara también con el cruce de histogramas sobre el subconjunto donde ambos
producen estimaciones; se informa por separado su cobertura.

Para seleccionar α y λ sin labels, `python scripts/calibrate_crossing_selfsupervised.py
--output experiments/runs/ar_cruce_autocalibrado.json` divide cada ventana en
dos vistas disjuntas: compara la predicción de la primera con el cruce de la
segunda y selecciona por eje en grabaciones de validación distintas. El reporte
incluye métricas frente a labels de test, que no se usan para seleccionar
parámetros. La referencia de la segunda vista es ruidosa y solo se incluyen
ventanas con cruces válidos en ambas; minimizar ese criterio no garantiza
minimizar el error de centroide ni generalizar a otros sensores.

Para analizar la dependencia con la velocidad retrospectiva de los labels,
`python scripts/evaluate_crossing_speed.py --output
experiments/runs/ar_cruce_velocidad.json` agrupa por terciles calculados en
train y compara ajustes en las mismas ventanas válidas. Además selecciona
parámetros supervisados por velocidad y pérdida en validación y los evalúa en
test. Esta selección no es autocalibración: la velocidad del label no está
disponible automáticamente en inferencia. Se excluyen intervalos entre labels
fuera de 5–15 ms y se informan cobertura, conteos y eventos retenidos.

Para estimar la velocidad sin labels, `python scripts/evaluate_event_speed.py
--output experiments/runs/ar_velocidad_causal.json` usa desplazamientos de un
AR fijo y los suaviza causalmente. Los terciles se calculan con eventos de
train; los parámetros por tercil se seleccionan **con labels** de validación.
El mismo ajuste se evalúa para todas las pérdidas, con fallback al AR fijo si
no hay velocidad disponible. El reporte compara contra labels de test sobre
las mismas ventanas e incluye cobertura y precisión de la velocidad.
Con `--estimator regression`, ajusta x(t) e y(t) por mínimos cuadrados usando
los eventos conservados de cada ventana, con al menos dos tiempos distintos.
La conversión física asume pixel pitch de 15 µm y magnificación de 0.5;
no afecta la comparación en píxeles por segundo.

Como alternativa, `--event-count-range MIN MAX` selecciona un límite aleatorio
de eventos por ventana; no agrega eventos a las ventanas más escasas y no se
puede combinar con `--event-dropout`.

Se recalcula `dt` entre eventos conservados a partir de los tiempos guardados;
si los shards son float16 puede haber un pequeño error de cuantización. Si una
ventana queda vacía se conserva la convención existente de una secuencia
nula de largo 1. La eliminación ocurre después del límite indicado en el manifest, por
lo que no recupera eventos más antiguos descartados al precomputar. Valida
aparte con grabaciones reales menos densas: esto no garantiza generalización.
Al retomar con `--resume`, indica de nuevo los flags de aumento deseados.

Para comparar el error de SHEBRNN contra AR(1) en la mitad de las secuencias
de validación, conservando juntas todas sus subaperturas:

```bash
MPLBACKEND=Agg python scripts/compare_ar_error.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy/manifest.json \
  --checkpoint experiments/runs/shebrnn_pixel_density_mix/shebrnn_epoch_31.pt \
  --calibration data/raw/Data_DISTRIBUTE/Dataset01/Formatted_Dataset01_Subaperture01_DISTRIBUTE.mat \
  --fraction 0.5 --drop 0.99 --seed 42 \
  --output experiments/runs/comparacion_valid_ep31_99.json
```

Genera un resumen JSON y un CSV por subapertura (los archivos no deben existir).
Ambos modelos usan los mismos eventos reducidos del flujo original y los tiempos
de los labels. AR se calibra contra el baseline guardado de una subapertura de
entrenamiento y sus parámetros quedan fijos; es una aproximación del baseline,
no una optimización de AR para densidad baja. La mejora relativa es
`100 * (RMSE_AR - RMSE_SHEBRNN) / RMSE_AR`; positiva favorece a SHEBRNN.
El RMSE agregado pondera todos los frames comunes por igual. Esto es una
evaluación de validación, no de test independiente.

`scripts/compare_ar_robust.py` repite esta comparación con `--seeds 42 43 44` y
`--drops 0.97 0.99`. Recibe `--manifest`, `--checkpoint`, `--output` y
`--calibrations` seguido de uno o más MAT de entrenamiento. Ajusta alpha y
offset por eje y densidad contra los labels de esas grabaciones usando semillas
101 y 102; mantiene los parámetros fijos al evaluar validación. El JSON guarda
los parámetros y resultados agregados y el CSV los resultados por secuencia,
semilla, densidad y baseline. La selección de secuencias permanece fija con
semilla 42, independientemente de las semillas de eliminación de eventos.
Solo cuatro secuencias de validación no bastan para concluir significancia
estadística ni generalización a grabaciones nuevas.

## Ablación de ventana temporal y test reservado

`scripts/preprocess.py` permite crear datasets independientes para contextos de 10, 20
y 50 ms. Por defecto mantiene `Dataset02,03,04,06,25,28,32,35` en validación y
reserva grabaciones completas `Dataset08,11,26,34` para test; esas secuencias
no se incluyen en entrenamiento. Los shards antiguos no se modifican. Para
mantener comparable la capacidad y capturar la mayoría de ventanas de 50 ms,
usar el mismo tope de 1024 eventos:

```bash
for ms in 10 20 50; do
  MPLBACKEND=Agg python scripts/preprocess.py \
    --target-unit pixel --input-unit pixel \
    --window-ms "$ms" --max-events 1024 \
    --out-root "data/processed/SHEBRNN_PT_pixel_rawxy_${ms}ms"
done
```

Entrena un modelo independiente por ventana, conservando la mezcla de
densidades 30/50/20 y validando con la mezcla reproducible:

```bash
for ms in 10 20 50; do
  MPLBACKEND=Agg python scripts/train.py \
    --manifest "data/processed/SHEBRNN_PT_pixel_rawxy_${ms}ms/manifest.json" \
    --out-root "experiments/runs/shebrnn_context_${ms}ms" \
    --event-density-mix --validation-augmentation --epochs 20
done
```

Al terminar cada corrida, `scripts/evaluate.py --split test --event-density-mix` evalúa
el test reservado. Por ejemplo:

```bash
MPLBACKEND=Agg python scripts/evaluate.py \
  --manifest data/processed/SHEBRNN_PT_pixel_rawxy_50ms/manifest.json \
  --checkpoint experiments/runs/shebrnn_context_50ms/shebrnn_epoch_65.pt \
  --split test --event-density-mix --density-seed 42 \
  --save experiments/runs/shebrnn_context_50ms/test_epoch65_x.png
```

El evaluador mantiene bloqueadas las ventanas de test al entrenar. Usa los
mismos labels y transformaciones de densidad; al comparar resultados, elegir
checkpoints según validación antes de consultar test. 1024 es el máximo común:
algunas ventanas de 50 ms pueden superar ese tope y solo conservan los eventos
más recientes. El contexto real por ventana es por tanto `min(ventana,
duracion de los ultimos 1024 eventos)`.
Los checkpoints de corridas antiguas usaron estos IDs mientras eran parte de
train; no son válidos para una evaluación independiente sobre este nuevo test.
Hay que entrenar modelos nuevos con estos manifests.

Para visualizar una grabación con densidad reducida simulada:

```bash
CUDA_VISIBLE_DEVICES="" python scripts/plot_mat.py \
  data/raw/Data_DISTRIBUTE/Dataset04/Formatted_Dataset04_Subaperture01_DISTRIBUTE.mat \
  --rnn experiments/runs/shebrnn_pixel_density_resumed/shebrnn_epoch_11.pt \
  --inicio 0 --fin 0.1 --paso-us 1000 --quitar-eventos 0.7
```

Se elimina el 70% de los eventos del archivo antes de construir las ventanas.
La nube scatter y el modelo usan exactamente los mismos eventos conservados;
las etiquetas y el archivo original no cambian. `--semilla` controla la selección
repetible. Esta simulación no reemplaza una evaluación en grabaciones reales.

Con NumPy, SciPy y Matplotlib instalados, ejecuta desde la raíz del proyecto:

```bash
python scripts/plot_mat.py data/raw/Data_DISTRIBUTE/Dataset04/Formatted_Dataset04_Subaperture01_DISTRIBUTE.mat --inicio 0 --fin 0.1
```

Los paneles X vs. tiempo e Y vs. tiempo muestran los eventos como puntos y las
etiquetas `xPos_Frame`/`yPos_Frame` de la cámara normal como líneas. Las coordenadas
están en píxeles locales de la subapertura y el tiempo está en segundos desde el
primer frame. Omite `--inicio` y `--fin` para ver el archivo completo, o agrega
`--guardar comparacion.png` para guardar la figura sin abrir una ventana.

Para estimar a 100 µs, agrega `--ar1` y/o `--rnn shebrnn_epoch_100.pt`
(la RNN requiere PyTorch):

```bash
python scripts/plot_mat.py data/raw/Data_DISTRIBUTE/Dataset04/Formatted_Dataset04_Subaperture01_DISTRIBUTE.mat --inicio 0 --fin 0.1 --ar1 --rnn experiments/runs/shebrnn_pixel_rawxy/shebrnn_epoch_100.pt
```

- `--ar1` dibuja en verde un AR(1) recursivo sobre eventos positivos. Su ganancia y
  offset se ajustan para reproducir `xPos_AR1`/`yPos_AR1`, considerando los 3500 µs
  que `compile_public_dataset.m` suma a los eventos. Es una aproximación: el `.mat`
  solo guarda el AR(1) original en los tiempos de frame.
- `--rnn` dibuja en violeta la SHEBRNN evaluada con los mismos 10 ms y 512 eventos
  usados en `scripts/preprocess.py`.
- `--paso-us` cambia la resolución temporal; por defecto es `100`.
