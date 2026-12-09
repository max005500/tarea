# Contexto de sesión: Diagnóstico de entrenamiento y alineación de flujo (`fluxaligned`)

**Fecha:** 2026-12-09  
**Conversación origen:** `71457c20-c275-4c22-8aef-3422af74e758`  
**Entorno Python con PyTorch/NumPy:** `/home/max008800/miniconda3/envs/opticals/bin/python`

---

## 1. Resumen ejecutivo

1. Se revisó el entrenamiento `experiments/runs/flujo_frames_kfold_shards_b256/fold_1` (`history.json`, épocas 1–6) y se generó la gráfica `experiments/runs/flujo_frames_kfold_shards_b256/fold_1/training_metrics.png`.
2. El modelo estaba estancado (`train r ≈ 0.107`, `valid r ≈ -0.024..+0.042`, `valid RMSE ≈ 0.5013..0.5071` frente a baseline `0.5016`, y varianza de predicción `~75x` menor que la varianza del target).
3. Al auditar los datos se descartaron errores en los shards, en el filtrado `_tonic` y en la normalización por bloques de 3 s.
4. Se detectó la causa principal: **desincronización temporal lineal** entre `t_frame_eventos_us` (calculado con `fps_normal = 449.0`) y `mati_normal`. El FPS efectivo medido por correlación cruzada en las tres grabaciones analizadas de `data/fluxaligned/` es **`~447.07 Hz`** (deriva de `-1.91` a `-1.93` frames/s, es decir `-4.3 ms/s`), más un offset inicial por grabación y un salto de `~1.03 s` en `055408`.
5. Al cierre de la sesión, el usuario pidió **corregir los `.npz` en una carpeta nueva** (sin tocar los originales) y **convertirlos a shards**, esperando a que terminara la exportación de la 4ª grabación en `data/fluxaligned/`, la cual **ya finalizó** (`flujo_frames_3c7588f239fc4e939521d0b223f358cf`).

---

## 2. Estado del entrenamiento analizado (`fold_1`)

- **Carpeta:** `experiments/runs/flujo_frames_kfold_shards_b256/fold_1/`
- **Gráfica generada:** `experiments/runs/flujo_frames_kfold_shards_b256/fold_1/training_metrics.png`
- **Configuración (`config.json`):** `schema = flux-frame-shebrnn-v1`, `shard_manifest = data/processed/flujo_frames_shards/manifest.json`, `heldout = event_camera_20261107_055408_284787.raw`, `window_us = 2227`, `batch_size = 256`, `hidden_size = 32`, `num_layers = 2`.
- **Métricas (`history.json`, épocas 1–6):**
  - `train RMSE`: `0.49327 -> 0.49306` (baseline `0.49588`), `train r`: `0.1031 -> 0.1070`.
  - `valid RMSE`: `0.50229, 0.50187, 0.50664, 0.50132, 0.50381, 0.50713` (baseline `0.50163`).
  - `valid r`: `+0.0279, +0.0195, -0.0115, +0.0418, -0.0244, +0.0071`.
  - `valid bias`: `+0.0293, -0.0168, -0.0549, +0.0094, -0.0104, -0.0713`.
  - `prediction_variance`: `~0.0033` en train y `8e-6..1.6e-3` en valid (vs `target_variance ≈ 0.25`).

---

## 3. Verificaciones sobre los datos y descartes

### 3.1 Shards vs `.npz` originales (`data/processed/flujo_frames_shards` vs `data/flujo/`)
- Se compararon las etiquetas `targets` de los shards contra `mati_normal[utilizable]` en **todos los 180 bloques**: **180/180 idénticos** (`0` discrepancias).
- Los shards no introducen cambios de etiquetas ni desalineación adicional.

### 3.2 Variante `original` vs `filtrado` (`_tonic.npz`)
- Comparados en 8 bloques: el filtrado reduce ~5–10 % los eventos (p. ej. `11.8 -> 10.7` o `65.0 -> 62.4` eventos/ventana).
- El desfase temporal por bloque y las correlaciones son prácticamente idénticos en ambas variantes.
- La densidad de eventos depende de la grabación (~9–15 ev/ventana en `234905`, `055408`, `224103`; ~55–65 en `215230`).

### 3.3 Normalización por bloques de 3 s vs flujo crudo vs normalización global
- Probado en `234905` y `224103` comparando `mati_normal` (bloque 3 s), `flujo_normal` crudo y `flujo_normal / media_global_ROI - 1`.
- El lag óptimo y los picos de correlación intra-bloque son **exactamente iguales (`0` frames de diferencia en todos los bloques)** porque la normalización por bloque es una transformación afín por ROI.
- Variación entre bloques de la media global de flujo: `std/mean = 0.012` en `234905` y `0.037` en `224103`.

---

## 4. Hallazgo principal: deriva de reloj / `fps_normal` en `t_frame_eventos_us`

- La ventana de eventos `[t_inicio_intervalo_eventos_us, t_frame_eventos_us)` se recorta correctamente hacia atrás desde `t_frame_eventos_us`.
- Sin embargo, al verificar `t_frame_eventos_us` en `data/fluxaligned/` se comprobó que **no es un timestamp medido**, sino una fórmula exacta:
  `t_frame_eventos_us = ancla_eventos_us + (frames_normal - frame_ancla) * 1e6 / 449.0`
  (residuo máximo `±0.50 µs` por redondeo a entero; periodo `2227.1715 µs = 449.000 Hz`; `frames_normal` continuos sin saltos `0..N-1`).
- Mediante correlación cruzada (FFT) entre el conteo de eventos por ventana y `mati_normal` (validada con ROIs pares vs impares independientes y control nulo de ROIs barajadas donde `r ≈ 0.02`), se midió una **deriva lineal común** de `-1.91` a `-1.93` frames/s en las grabaciones.

### Resultados de la prueba de corrección de FPS (`/home/max008800/.gemini/antigravity-acp/brain/71457c20-c275-4c22-8aef-3422af74e758/scratch/fps_test.py`)

| Grabación | Carpeta en `data/fluxaligned/` | Bloques / Frames | `fps` pendiente 0 | Offset residual | `r(lag=0)` medio antes → después | Estado tras corregir |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `20261125_234905_308202.raw` | `flujo_frames_779103e82e0742b48adb04ef1e4fd894` | 15 / 20093 | **447.064 Hz** | `-8 frames` (`-17.9 ms`) | `+0.059` → **`+0.592`** | `lag = 0` en 15/15 bloques (`-1` en 2) |
| `20261107_055408_284787.raw` | `flujo_frames_b4692923a3764b9fa435d1375852c254` | 19 / 25141 | **447.075 Hz** | `+451 frames` (`+1008.8 ms`, tramo 2) | `+0.024` → `+0.371` (`0.53–0.57` en blk 6–17) | Salto de ~1.03 s entre blk 5 y 6; blk 0–4 quedan en lag `+460`, blk 5 en `+106`, blk 6–17 en `0` |
| `20261123_224103_400467.raw` | `flujo_frames_b542153332534623a870b93f6487df18` | 27 / 35245 | **447.066 Hz** | `+25 frames` (`+55.9 ms`) | `+0.008` → **`+0.531`** | `lag = 0` en 25/26 bloques completos (`blk 25` queda en `-325`, `r=0.15`) |
| `20261125_215230_294259.raw` | `flujo_frames_3c7588f239fc4e939521d0b223f358cf` | 29 / 38015 | *(pendiente medir en `fluxaligned`; en `data/flujo` tenía pendiente `-1.923` frames/s)* | *(pendiente)* | *(pendiente)* | Exportación recién completada (`manifest.json` + 58 `.npz`) |

---

## 5. Detalles del formato `optical-flujo-frames-v2` y pipeline de entrenamiento

### 5.1 Estructura observada en `data/fluxaligned/`
- `schema`: `"optical-flujo-frames-v2"` (verificado en los 4 manifests).
- `dt` en `X[:, 3]`: `0.0` en el primer evento de cada ROI dentro del bloque y `np.diff(event_t_us)` en los siguientes.
- `historia_inicio` / `historia_fin`: índices absolutos dentro de `X` del bloque (`[0..len(X)]`).
- Variantes por bloque: `split/bloque_XXXXXX.npz` y `split/bloque_XXXXXX_tonic.npz`.
- Restricción importante:
  - `scripts/train_flux_frames.py` (línea 31) valida `manifest.get("schema") != "optical-flujo-frames-v1"`.
  - `scripts/prepare_flux_shards.py` llama a `sources_from_manifests` de `train_flux_frames.py`, por lo que actualmente **rechazará `optical-flujo-frames-v2`** a menos que se actualice `sources_from_manifests` (o se decida cómo manejar `v2` / intervalos vacíos).
  - En `v2`, las muestras sin eventos tienen `actividad_eventos = False`, `historia_inicio == historia_fin`, pero siguen teniendo `utilizable = True` (excepto el frame 0 / intervalos incompletos), igual que espera `frame_windows` en `train_flux_frames.py`.

### 5.2 Otros puntos a mejorar en el entrenamiento (independientes del desfase)
1. **Mezcla entre shards en `scripts/flux_shards.py`:** `FluxShards.__iter__` baraja shards y muestras intra-shard, pero no mezcla muestras entre shards (8192 muestras consecutivas del mismo bloque), causando saltos en `valid bias`. Conviene agregar un *shuffle buffer* en `FluxShards` o al generar shards.
2. **Normalización de entrada espacial en `SHEBRNN`:** `x_local_px` e `y_local_px` entran en `[-11, +11]` con `input_xy_divisor=1.0` en `train_flux_frames.py`.
3. **Optimizador:** `AdamW(lr=0.001)` sin *LR scheduler*.

---

## 6. Próximos pasos acordados (pendientes de ejecutar)

1. **Medir el FPS y offset de la 4ª grabación recién exportada (`215230`):**
   ```bash
   /home/max008800/miniconda3/envs/opticals/bin/python \
     /home/max008800/.gemini/antigravity-acp/brain/71457c20-c275-4c22-8aef-3422af74e758/scratch/fps_test.py \
     data/fluxaligned/flujo_frames_3c7588f239fc4e939521d0b223f358cf
   ```
2. **Definir detalles de la corrección antes de escribir `data/fluxaligned_fix/`:**
   - **FPS:** usar un FPS común `447.07` (o el promedio de las 4 grabaciones) vs por grabación.
   - **Salto en `055408`:** corregir por tramos (offset separado para bloques 0–4 y bloques 6–17, marcando bloque 5 como no utilizable) vs excluir bloques 0–5.
   - **Bloque 25 de `224103`:** verificar por qué cae a `lag=-325, r=0.15` (posible salto o baja calidad al final) y decidir si marcarlo no utilizable.
3. **Generar los `.npz` corregidos en `data/fluxaligned_fix/`:**
   - Unir eventos por grabación (tanto `original` como `_tonic.npz`), recalcular `t_frame_eventos_us` y `t_inicio_intervalo_eventos_us`, rebanar `X`, `event_t_us`, `event_offsets`, `historia_inicio`, `historia_fin`, actualizar `actividad_eventos`, `utilizable` (invalidar bordes sin cobertura), `manifest.json` (`fps_normal`, particiones, metadatos de corrección), y verificar con auditoría que `lag = 0` en todos los bloques utilizables.
4. **Habilitar soporte `v2` en `sources_from_manifests` (`scripts/train_flux_frames.py`) y convertir `data/fluxaligned_fix/` a shards** con `scripts/prepare_flux_shards.py` (por ejemplo en `data/processed/flujo_frames_aligned_fix_shards`).
5. **Reentrenar un piloto / fold 1** y verificar el salto en `valid r` y `RMSE`.

---

## 7. Actualización 2026-12-09: pasos 1–5 de la sección 6 ejecutados

### 7.1 Causa confirmada de forma independiente
- `parametros.txt` de la cámara normal registra `frames_perdidos_camara`: **0** (`234905`), **459** (`055408`), **1682** (`224103`) y **9434** (`215230`). Los saltos de desfase son frames perdidos por la cámara; los saltos consecutivos están separados ~500 frames.
- Los timestamps de los nombres `frame_*.raw` son de escritura a disco (≈40–50 archivos/s), no de captura: no sirven para sincronizar.

### 7.2 Medición final (`scripts/align_flux_frames.py --solo-medir`)

| Grabación | FPS efectivo | `t_frame(0) − T0` | Tramos alineados (frames: perdidos acumulados) | Frames alineados |
| :--- | :---: | :---: | :--- | :---: |
| `215230` | 447.0671 | −17.11 ms | 9–32017: 0; –32517: 74; –33017: 595; –33517: 1396; –34016: 1883; –34516: 2403 | 34123 / 38015 |
| `234905` | 447.0650 | −16.84 ms | 9–20014: 0 | 19941 / 20093 |
| `055408` | 447.0677 | −19.32 ms | 10–7504: 0; –8004: 354; –24582: 459 | 24380 / 25141 |
| `224103` | 447.0645 | +55.90 ms | 0–34018: 0; –34519: 325 | 34423 / 35245 |

Modelo: `t_frame(f) = T0 + (f·(1+β) + δ + L(f))·P0`, con `L(f)` entero por tramos. Residuo subframe RMS 0.01–0.07 frame. En los ocho saltos (dos de `055408`, uno de `224103`, cinco de `215230`) se comprobó que la frontera detectada coincide al frame exacto con la caída de la correlación frame a frame.

### 7.3 Decisiones aplicadas (dudas del paso 2)
- **FPS:** periodo efectivo de cada grabación para los tiempos; `fps_normal = 447.07` común en los manifests (ventana de entrenamiento de 2237 µs).
- **Salto en `055408`:** son dos saltos (354 en el frame 7504 y 105 más en el 8004); se corrige por tramos y solo se descartan 32 frames a cada lado de cada salto, no bloques completos.
- **Bloque 25 de `224103`:** salto de 325 frames en el frame 34018; se recupera hasta el 34519. Después no hay eventos exportados.
- **Final de `215230`:** cinco saltos entre 32017 y 34516, recuperados; desde 34516 no hay eventos exportados (recuperarlos exige reexportar eventos desde el RAW).
- No son utilizables: frames sin eventos exportados, tramos sin sincronía verificable y la guarda de cada salto.

### 7.4 Salidas generadas (los originales no se modificaron)
- `data/fluxaligned_fix/`: 180 `.npz`, manifests con `correccion_alineacion` y `auditoria.json`. Muestras utilizables por variante: 2593316 + 1515204 + 1852880 + 2616148 = 8577548.
- `data/processed/flujo_frames_aligned_fix_shards/`: 2180 shards, 17155096 muestras, `window_us = 2237`.
- `experiments/runs/flujo_frames_aligned_fix_piloto_fold1/`: piloto (ver 7.6).
- Código: `scripts/align_flux_frames.py`, `tests/test_align_flux_frames.py`; `sources_from_manifests` acepta `optical-flujo-frames-v2`; sección nueva en `README.md`.

### 7.5 Verificaciones realizadas
- Auditoría sobre los archivos escritos: en los 172 bloques-variante con muestras, el máximo de correlación conteo-flujo está en desfase 0. `r(lag=0)` medio por grabación (original): 0.734 (`215230`), 0.609 (`234905`), 0.592 (`055408`), 0.544 (`224103`); antes 0.01–0.06.
- Eventos: en las 4 grabaciones y ambas variantes, los `.npz` corregidos contienen exactamente los eventos del original dentro de su intervalo (conteos y huellas por ROI idénticos), con `dt` y orden correctos. Etiquetas idénticas.
- Shards frente a `.npz` corregidos: etiquetas y longitudes idénticas en los 172 bloques; ventanas de eventos idénticas en la muestra comparada (135).

### 7.6 Piloto fold 1 (misma configuración que la corrida estancada: test = `055408`, batch 256, todas las muestras, 2 épocas)

| | Estancada ép. 1 | Corregido ép. 1 | Estancada ép. 2 | Corregido ép. 2 |
| :--- | :---: | :---: | :---: | :---: |
| train `r` | 0.103 | **0.724** | 0.098 | **0.740** |
| train RMSE (baseline) | 0.493 (0.496) | 0.349 (0.506) | 0.494 (0.496) | 0.340 (0.506) |
| valid `r` | +0.028 | **+0.710** | +0.020 | **+0.667** |
| valid RMSE (baseline) | 0.502 (0.502) | **0.369** (0.514) | 0.502 (0.502) | 0.479 (0.514) |
| valid bias | +0.029 | −0.061 | −0.017 | **+0.239** |

Test en `055408` con el mejor checkpoint (época 1): `r = +0.712`, RMSE 0.439 (baseline 0.576), bias −0.096, varianza de predicción 0.073 frente a 0.332 del target.

### 7.7 Pendiente / observaciones
- **Inestabilidad entre épocas:** en la época 2 la correlación de validación se mantiene (0.667) pero el sesgo salta a +0.239 y el RMSE sube a 0.479. Es el mismo patrón de saltos de `valid bias` de la corrida estancada, ahora amplificado porque el modelo sí responde. La causa propuesta en 5.2.1 (sin mezcla entre shards) **no se ha verificado**. Otra hipótesis no verificada: la etiqueta está normalizada por bloque y ROI pero la entrada no, y la densidad de eventos cambia ~5× entre grabaciones.
- Los puntos de 5.2 (mezcla entre shards, normalización espacial, scheduler) no se abordaron.
- `data/processed/flujo_frames_burn_shards/` deriva de los shards antiguos y conserva el desfase; hay que regenerarlo desde los shards corregidos si se entrena con Burn.
- La corrección es una calibración a posteriori que usa etiquetas de todos los bloques (2 parámetros por grabación y posición de saltos); no es aplicable en tiempo real sin sincronización por hardware.

### 7.8 Mezcla entre shards aplicada
- Prueba controlada en CPU: mismas 4608 muestras train y 2304 valid, 3 épocas,
  dos semillas, AdamW con lr=0.001. La mezcla global redujo el sesgo absoluto
  medio de validación de 0.095 a 0.021 y el RMSE medio de 0.499 a 0.465.
  Es evidencia en un subconjunto pequeño, no una prueba del dataset completo.
- `FluxShards.__iter__` ahora mezcla muestras de grupos de ocho shards por
  worker, incluido el grupo final parcial. La memoria está acotada a un grupo;
  no es mezcla global. Valid y test conservan su orden. No se añadió scheduler.
- Para iniciar una corrida limpia con este cambio, usar una salida nueva:
  `experiments/runs/flujo_frames_aligned_fix_kfold_mix8`, con los mismos shards
  corregidos, 40 épocas, batch 256 y dos workers.

### 7.9 Scheduler aplicado
- `train_flux_frames.py` usa ahora `ReduceLROnPlateau` sobre `valid_mse`:
  factor 0.5, patience 2, threshold relativo 1e-4 y min_lr 1e-5.
- Se reinicia por fold. El historial registra `learning_rate` y
  `next_learning_rate`; test no interviene.
- La corrida activa no incorpora este cambio. Para reiniciar sin sobrescribir
  resultados, usar `experiments/runs/flujo_frames_aligned_fix_kfold_mix8_scheduler`.

### 7.10 Resultados K-fold M0 (servidor, mix8 + scheduler) y M2
- M0 (ventana de un período, MSE), validación en la mejor época, leído de las
  gráficas: RMSE 0.345 / 0.355 / 0.374 / 0.348 y r 0.74 / 0.76 / 0.69 / 0.75.
  El cociente var(pred)/var(etiqueta) coincide con r² en los cuatro folds
  (0.53, 0.59, 0.47, 0.56): es compatible con suavizado por MSE, pero no
  demuestra que el predictor sea óptimo ni que falte información.
- `--variance-weight` (M1) añadido a `train_flux_frames.py` y `kfold_flux_frames.py`.
- M2: `scripts/train_flux_stream.py` (GRU con estado persistente dentro de cada
  bloque y tramo alineado, lee `data/fluxaligned_fix` sin shards, métrica de centelleo por
  bloque y spot, `best.pt` por error de centelleo y `best_mse.pt` por MSE).
  La penalización de varianza es temporal por spot/tramo. El piloto anterior
  agotó la GPU de 4 GB y no produjo métricas de épocas; sus resultados no
  validan esta versión. Pruebas en `tests/test_flux_stream.py`.
