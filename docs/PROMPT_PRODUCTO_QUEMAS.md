# Prompt: demo del producto "QuemaSegura" (riesgo de incendio y ventanas seguras para quemas agrícolas)

Copiar todo el bloque de abajo como primer mensaje al agente, o seguirlo a mano. "QuemaSegura" es un nombre de trabajo y el equipo puede cambiarlo.

---

Vas a construir la **demo funcional del producto** de BurrosMX para el Hackathon IA PUCP 2026. El producto vale el 65% de la nota:
- valor para el usuario: 20;
- uso del modelo de punta a punta: 15;
- originalidad: 10;
- reproducibilidad: 10;
- video: 10.

**Entrega:** martes 8 de diciembre, 23:59 (Lima). El repositorio debe ser público, con el producto y un video de 3 min como máximo.

## 1. Qué es el producto

**Usuario:**
- comunidades campesinas y agricultores del Callejón de Huaylas (Áncash);
- en segundo plano, municipalidades, el Parque Nacional Huascarán y bomberos forestales.

**Problema:** muchos incendios en la sierra empiezan como quemas agrícolas que se salen de control cuando el viento sube o el aire está seco. Hay que verificar con una fuente (SERFOR/INDECI) la cifra que se use en el pitch. Hoy la decisión de cuándo quemar se toma sin pronóstico local. Las apps de clima usan grillas de ~27 km: dan un solo valor para Huaraz (3,050 m) y el nevado de al lado (6,000 m).

**Qué hace:** con el GFS actual y nuestro modelo de downscaling (27 km → 3 km), para las próximas 48–72 h:
1. un **mapa de riesgo de incendio a 3 km** por hora;
2. para cada localidad, las **ventanas horarias seguras para quemar** ("seguro de 7 a 10 h; no quemar de 12 a 17 h: viento fuerte y aire seco") con un semáforo;
3. la **tendencia** (¿el riesgo sube o baja en los próximos días?);
4. un **indicador de confianza**, a partir del desacuerdo entre los modelos del ensamble.

**Por qué es diferente:** usa las 4 variables del modelo (los índices de incendio se calculan justo con T, humedad y viento), resuelve el valle a 3 km y no es uno de los ejemplos de los organizadores. Esos ejemplos son heladas, expediciones, vigilancia municipal y turismo.

## 2. Rama y qué leer primero

1. Crea tu rama desde el último commit de `ml/burrosmx-r8`: `git fetch origin && git checkout -b producto/quema-segura origin/ml/burrosmx-r8`.
2. Lee, en este orden:
   - `REPORTE_PRODUCTO.md`: la plantilla que el jurado lee. El producto debe poder responder cada sección.
   - `app/gfs_forecast.py` y `app/ejemplo_producto.py`: cómo bajar el GFS actual de Open-Meteo y un ejemplo de punta a punta. El modelo de ese ejemplo es de relleno: **no lo uses**.
   - `modelo_r12.py`: la clase `Corrida12(carpeta).predecir(X, times)`, inferencia de producto con paridad exacta con el entrenamiento.
   - `docs/INVESTIGACION_R8_R9.md` §5.8: por qué usamos un **ensamble chico** y el desacuerdo como confianza.
   - `GUIA_EQUIPO.md`: instalación, y cómo bajar `data/static.npz` de Kaggle.

## 3. Modelo (lo que debe usar el producto)

**Pesos:** descomprime `BurrosMX_R8_R13_pesos_resultados.zip` en la raíz del repo. Deja `train/runs/full_*/` con `model.pt`, `stats.npz` y `args.json`. Se necesita además `data/static.npz`.

**Ensamble del producto:** 5 familias distintas, con **promedio simple** y sin pesos.

| Miembro | Carpetas |
|---|---|
| U-Net destilada (promedio de 3 semillas) | `full_r12_moe_unet_distill`, `full_r13_moe_unet_distill_s1`, `full_r13_moe_unet_distill_s2` |
| Operador destilado | `full_r11_operator_distill` |
| Dilated destilado | `full_r11_dilated_distill` |
| Pyramid destilado | `full_r11_pyramid_distill` |
| Warp + orografía | `full_r8_warp_oro` |

- **Predicción:** promedio de los 5 miembros.
- **Confianza:** desviación estándar entre los 5, por celda y hora.
- En Kaggle, el ensamble de 36 miembros dio 0.50752 y un modelo único 0.49606. En el producto no se usa un modelo solo.

**Detalles de inferencia:**
- `Corrida12` necesita **contexto de horas**: lags −3…+3 h, la media de ±12 h y el GFS de las 00 UTC del día.
  - Baja con `past_hours=36` y `forecast_hours = horizonte + 12`.
  - Predice todo el bloque y recorta los bordes después.
  - Si le pasas solo las horas que quieres mostrar, las predicciones de los bordes cambian.
- **Orientación:** la salida es `(horas, 70, 35, 4)` en RH (%), T (K), U, V (m/s). La **fila 0 es el sur** y las latitudes son `static['wrf_lats']`, ascendentes. Al graficar, usa `origin='lower'`.
- **Horas:** vienen en UTC (`YYYYMMDDHH`). Al usuario muéstralas en **hora de Lima (UTC−5)**.
- **Tiempo de inferencia:** mide cuánto tarda el pronóstico de 24 h en CPU y anótalo en `REPORTE_PRODUCTO.md`, que lo pide.
- **GFS:** usa `get_gfs_forecast(..., cache_path='app/gfs_cache.npz', cache_max_age_h=3)`. No descargues en cada interacción: Open-Meteo limita las llamadas y cada grilla cuesta ~221. Es **solo para el producto**: no se usa para entrenar ni para Kaggle.

## 4. Derivados y riesgo (`app/riesgo.py`, funciones puras y testeables)

**Variables derivadas:**
- T en °C y velocidad del viento `hypot(U, V)`.
- Dirección meteorológica, de donde viene el viento.
- Punto de rocío (Magnus) y VPD en hPa.

**Índice de Fosberg (FFWI):** usa T en °F, RH en % y viento en mph, y el resultado se acota a 0–100.
- Humedad de equilibrio `m`:
  - si RH < 10: `m = 0.03229 + 0.281073·RH − 0.000578·RH·T`
  - si 10 ≤ RH < 50: `m = 2.22749 + 0.160107·RH − 0.01478·T`
  - si RH ≥ 50: `m = 21.0606 + 0.005565·RH² − 0.00035·RH·T − 0.483199·RH`
- `η = 1 − 2(m/30) + 1.5(m/30)² − 0.5(m/30)³`
- `FFWI = η·sqrt(1 + U²)/0.3002`
- **Valores de control para el test:**

  | T (°F) | RH (%) | Viento (mph) | FFWI |
  |---|---|---|---|
  | 70 | 30 | 10 | 21.97 |
  | 70 | 30 | 0 | 2.186 |
  | 86 | 15 | 20 | 53.0 |
  | 50 | 80 | 5 | 4.54 |

**Hot-Dry-Windy de superficie:** `HDW = VPD (hPa) × viento (m/s)`. Es una aproximación con datos de superficie; el índice original usa la capa baja de la atmósfera. Muéstralo como secundario.

**Categoría de riesgo** por celda y hora, según el FFWI: bajo < 20 ≤ moderado < 35 ≤ alto < 50 ≤ extremo.

**Ventanas de quema** por localidad: usa el promedio de 3×3 celdas alrededor del punto y evalúa hora por hora en hora de Lima.

| Estado | Condición |
|---|---|
| **No quemar** | Viento ≥ 6 m/s, o RH < 30%, o FFWI ≥ 50. También si en las **6 h siguientes** hay viento ≥ 8 m/s o RH < 25%: el fuego sigue encendido después de prender |
| **Segura** | Solo entre 06 y 17 h. Viento entre 1 y 4 m/s (algo de viento dispersa el humo; la calma total lo estanca), RH ≥ 40%, T ≤ 22 °C y FFWI < 30, sin "no quemar" en las 6 h siguientes. Además, la **confianza no puede ser baja**; si lo es, baja a "Precaución" |
| **Precaución** | Todo lo demás |

- Una **ventana** son ≥ 2 horas seguidas en "Segura".
- **Los umbrales son preliminares.** Van en un diccionario de configuración y el producto lo dice. Hay que validarlos con un experto (SERFOR o bomberos forestales) antes de presentarlos como recomendación. Revisa también la normativa sobre quemas para el pitch.

**Confianza:** usa la desviación estándar del ensamble en viento y RH, normalizada por los denominadores de la métrica (U, V 2.68/2.09; RH 25.36). Clasifícala en alta/media/baja con los terciles de esa desviación en un periodo histórico de referencia (julio de 2024). Guarda los umbrales en la configuración.

**Tendencia:** el FFWI máximo diario por localidad para hoy, mañana y pasado mañana, con una flecha que sube o baja.

## 5. Interfaz (Streamlit, `app/quema_segura.py`)

**Barra lateral:**
- **Modo en vivo** (GFS actual) o **histórico**, con fecha (por defecto, temporada seca: `2024-07-15`, vía `start_date`/`end_date` con 1 día de margen antes).
- Localidad y horizonte (24/48/72 h).

**Pestañas:**
1. **"¿Puedo quemar?"**: el semáforo grande de la localidad para hoy, las ventanas seguras de las próximas 72 h en texto simple ("Mañana: seguro de 7 a 10 am") y una línea de tiempo por hora coloreada por estado, con viento, RH y T.
2. **Mapa de riesgo**:
   - un mapa a 3 km del FFWI con slider de hora;
   - las localidades marcadas;
   - una **comparación lado a lado con el GFS de 27 km** interpolado. Es la imagen clave del video.
3. **Tendencia**: el riesgo máximo diario por localidad.
4. **Cómo funciona**:
   - de dónde sale el GFS;
   - el modelo y su score en Kaggle (0.50752);
   - la validación cronológica;
   - la confianza;
   - las limitaciones.

**Mensajes que deben verse siempre:**
- Es una herramienta de apoyo: no reemplaza la autorización ni el criterio de las autoridades.
- Los umbrales son preliminares.
- El modelo se entrenó con febrero–junio de 2024. En la época de lluvias (diciembre) el régimen es otro, y eso se refleja en la confianza.

**Localidades iniciales:** las coordenadas son **aproximadas y hay que verificarlas**. Descarta cualquier punto fuera del dominio: lat [−10.264, −8.403] y lon [−78.033, −77.104].

| Localidad | Lat | Lon |
|---|---|---|
| Huaraz | −9.527 | −77.528 |
| Caraz | −9.048 | −77.810 |
| Yungay | −9.139 | −77.745 |
| Carhuaz | −9.282 | −77.646 |
| Recuay | −9.722 | −77.456 |
| Chiquián | −10.152 | −77.158 |

Agrega algunas comunidades de la Cordillera Negra.

## 6. Reproducibilidad y calidad

- **Un comando:** `streamlit run app/quema_segura.py`. Agrega `streamlit` y la librería de mapas que uses a `requirements.txt`.
- **Modo sin internet:** si falla la descarga, usa `app/gfs_cache.npz` y avisa en pantalla. **Nunca inventes datos**: si no hay GFS, muestra el error.
- **Test** `app/test_riesgo.py`, basado en `assert` y corrible con `python app/test_riesgo.py`:
  - los valores de control del FFWI;
  - la lógica de las ventanas: un caso seguro, uno con viento fuerte 4 h después y uno con confianza baja;
  - la orientación de la grilla: el punto de Huaraz cae en la celda correcta.
- **README:** una sección "Producto" con instalación, pesos (qué zip y dónde va), el comando y capturas.
- **Rendimiento:** con cache, la app abre en menos de 30 s. Guarda las predicciones del ensamble en cache por corrida de GFS.
- Completa `REPORTE_PRODUCTO.md` con datos reales: arquitectura, pesos, LB 0.50752, validación local y tiempo de inferencia.

## 7. Reglas

- No enviar nada a Kaggle. Usar Open-Meteo solo para el producto.
- **Commits sin "Co-Authored-By" ni menciones a asistentes.** Commits locales y push al cerrar cada fase.
- No presentar los umbrales como oficiales. No inventar cifras para el pitch: cada número sale del producto o de una fuente citada.

## 8. Criterios de aceptación de la demo

- [ ] En modo histórico (`2024-07-15`) y en modo vivo, la app muestra mapa, semáforo, ventanas y tendencia **con el ensamble real**, no con el modelo de relleno.
- [ ] La comparación 27 km contra 3 km se ve clara en el mapa.
- [ ] La confianza baja cambia la recomendación ("Segura" pasa a "Precaución").
- [ ] `python app/test_riesgo.py` pasa.
- [ ] Desde un clon limpio, siguiendo el README, cualquiera del equipo la corre.
- [ ] `REPORTE_PRODUCTO.md` está completo con números reales, incluido el tiempo de inferencia.
- [ ] Hay un guion del video de 3 minutos:
  1. el problema, en 20 s;
  2. la imagen de 27 km contra 3 km;
  3. una decisión concreta en la app ("¿puedo quemar mañana en Carhuaz?");
  4. la confianza;
  5. el modelo y su score;
  6. cierre.
