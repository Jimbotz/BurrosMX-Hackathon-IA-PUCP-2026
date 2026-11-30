# Auditoría técnica BurrosMX R8–R13 y diseño R14

## Fuentes y alcance
Comparación byte a byte de los ZIP de `ml/burrosmx-r8` y `propuesta_riesgo`, más `PROMPT_SIGUIENTE_RONDA.md`, capturas de Kaggle y tres snapshots JSON de `docs/versiones/`. Se recuperan 108 registros de 36 configuraciones, sin los `.npy` ni pesos de los ZIP privados que el compañero describe. Los números de diagnósticos físicos provienen de `docs/INVESTIGACION_R8_R9.md` y se contrastaron con el código que los calcula, no se recalcularon sobre WRF oficial. No hay evidencia de ejecución R7 en estos snapshots.

## Campeones y cambio de distribución
R6 original: F1 selección ~0.492849, F0 0.493048, público 0.50721 (86 miembros). R13: F1 0.4949013424, F0 0.4953717108, público 0.50752 (36). Tres semillas U-Net destilada: F1 0.4891, F0 0.4907, público 0.49606. R13 mejora F0 ~0.002324 pero público apenas 0.00031. El leaderboard público no permite concluir cuál será mejor en privado. En captura: 17º, top 10 0.51154. No seleccionar por LB.

## Revisión del diagnóstico del viento
`analysis/diag_viento.py` toma errores del control MoE en F0 y separa media de dominio, media móvil 9×9 y resto. U pequeña escala 0.50, V 0.49; no son fracciones ortogonales (la suma puede ser <1 por términos cruzados), ni prueba de que ese error sea irreducible. 0.16 de sesgo hora/píxel, 0.28/0.30 persistencia por día, también pueden solaparse. Proyección del error en dirección del viento verdadero: 3.67 longitudinal, 1.29 transversal (~74% longitudinal); no es una descomposición pura de error de magnitud vs ángulo, especialmente con giros grandes o calma. U y V aportan ~64% del error normalizado de R13 en F0. La subestimación media de velocidad no justifica recalibración global: prueba previa empeoró.

El flujo fuerte pasa de 33% del train a 75% del test, y E/NE/etc. domina el test (~82% según el informe). El grupo conjunto fuerte+U<0 es 69% del test y 25% del train en `analysis/regimen_val.py` (umbral de todo train). F0 tenía 35 horas tipo test y F1 57: evidencia limitada. R14 usa umbral de tercil calculado SOLO sobre entrenamiento anterior a F2, horas Kaggle; no pretende reproducir exactamente estos recuentos. No usar test para entrenar, normalizar, destilar o escoger pesos. El diagnóstico test de la rama anterior solo analizó covariables y no etiquetas, pero influyó en hipótesis; declararlo.

## Resultados exactos individuales (metadatos)
| Configuración | F0 | F1 | F2 | Media |
|---|---:|---:|---:|---:|
| `r12_moe_unet_distill` | 0.485905 | 0.481011 | 0.502471 | 0.489796 |
| `r13_moe_unet_distill_s1` | 0.483886 | 0.483003 | 0.499177 | 0.488689 |
| `r13_moe_unet_distill_s2` | 0.482919 | 0.482002 | 0.497642 | 0.487521 |
| `r11_moe_distill_a3` | 0.480725 | 0.471221 | 0.498589 | 0.483512 |
| `r12_moe_distill_a1` | 0.479397 | 0.470906 | 0.499946 | 0.483416 |
| `r12_moe_born2` | 0.480593 | 0.473783 | 0.495203 | 0.483193 |
| `r12_moe_deep_distill` | 0.480102 | 0.472097 | 0.495066 | 0.482422 |
| `r12_moe_fis_distill` | 0.475874 | 0.469926 | 0.501423 | 0.482408 |
| `r10_moe_distill` | 0.478256 | 0.470795 | 0.494541 | 0.481197 |
| `r11_dilated_distill` | 0.473193 | 0.469103 | 0.495834 | 0.479377 |
| `r11_moe_distill_a7` | 0.475539 | 0.467232 | 0.491913 | 0.478228 |
| `r11_pyramid_distill` | 0.478806 | 0.462432 | 0.489959 | 0.477066 |
| `r11_operator_distill` | 0.474890 | 0.469131 | 0.486642 | 0.476888 |
| `r11_moe_distill_s9` | 0.475668 | 0.462861 | 0.490551 | 0.476360 |
| `r9_moe_aux` | 0.471336 | 0.468406 | 0.489263 | 0.476335 |
| `r8_moe_ctrl` | 0.472698 | 0.465289 | 0.489119 | 0.475702 |
| `r11_warp_distill` | 0.472170 | 0.457994 | 0.494587 | 0.474917 |
| `r12_moe_fis` | 0.467108 | 0.461164 | 0.494808 | 0.474360 |
| `r8_moe_oroterr` | 0.471199 | 0.459281 | 0.490812 | 0.473764 |
| `r12_moe_deep` | 0.469352 | 0.464506 | 0.487333 | 0.473730 |
| `r9_moe_regime_aux` | 0.466077 | 0.466447 | 0.487429 | 0.473318 |
| `r12_moe_unet` | 0.473125 | 0.462272 | 0.483423 | 0.472940 |
| `r9_moe_regime` | 0.468869 | 0.463054 | 0.486894 | 0.472939 |
| `r10_moe_aux_ms` | 0.466578 | 0.458864 | 0.492797 | 0.472746 |
| `r8_warp_oro` | 0.465202 | 0.463391 | 0.489585 | 0.472726 |
| `r9_operator_regime` | 0.468039 | 0.462650 | 0.486028 | 0.472239 |
| `r8_moe_terrain` | 0.466328 | 0.460211 | 0.488113 | 0.471551 |
| `r8_moe_oro` | 0.468560 | 0.469251 | 0.476402 | 0.471404 |
| `r10_moe_dstd` | 0.461786 | 0.462522 | 0.489662 | 0.471323 |
| `r10_moe_ms` | 0.470120 | 0.459936 | 0.483894 | 0.471317 |
| `r9_moe_sx` | 0.470636 | 0.460161 | 0.481799 | 0.470865 |
| `r12_moe_emb` | 0.468516 | 0.460415 | 0.483416 | 0.470782 |
| `r9_moe_sx_regime` | 0.469961 | 0.461365 | 0.479936 | 0.470421 |
| `r10_small_distill` | 0.469882 | 0.450170 | 0.488528 | 0.469527 |
| `r8_operator_oro` | 0.468313 | 0.459944 | 0.475426 | 0.467894 |
| `r8_moe_oro_wind` | 0.464827 | 0.451293 | 0.482871 | 0.466330 |

## Lectura por ronda
- R8: orografía y terreno no ganan solos; warp/orografía y MoE/oroterr aportan diversidad al pool reproducido. No hay ablación contra los 86 originales hasta R14.
- R9: ponderar train por régimen empeora MoE y queda neutro en operador; Sx no supera control; supervisión auxiliar +0.00063 promedio, menor que ruido de semilla. No repetir sin cambios.
- R10: destilación +0.005495 promedio contra control; pérdida multiescala y dstd empeoran. Alumno pequeño no es competitivo globalmente.
- R11: destilación en MoE, operador, warp, dilated y pyramid mejora en promedio; alpha 0.3 funciona en MoE; la segunda semilla de alpha 0.5 cae ~0.00484 respecto a la primera. Los destilados añaden poca diversidad porque comparten maestro. No concluir mejor ensamble solo por mejor alumno.
- R12: U-Net ConvNeXt sin maestro 0.472940 y con maestro 0.489796. Con alpha 0.1 no se mejora alpha 0.3. Embedding por celda 0.470782; profundidad plana y compuestas físicas no aportan mejora consistente. Segunda generación 0.483193, no supera primera. La combinación U-Net+destilación sí tiene evidencia, justifica transferirla a otras familias manteniendo alpha fijo.
- R13: promedio de tres semillas 0.4956 de media, frente a 0.488669 de media de scores individuales. Su resultado público 0.49606 no es comparable a un único checkpoint: son tres redes. Los errores reales de julio no se conocen, por lo que el argumento de cancelación de errores por diversidad es una hipótesis compatible con el LB y el subgrupo fuerte-este, no una prueba causal.

## Ensambles de la máquina RTX2060 (exactos del reporte R13)
| Pool | Miembros | F1 selección | F0 |
|---|---:|---:|---:|
| R6aprox | 13 | 0.492944 | 0.492427 |
| R6aprox + R8/R9 | 25 | 0.493230 | 0.494102 |
| R6aprox + R10–R13 (elegido) | 36 | 0.494901 | 0.495372 |
| Todos | 48 | 0.494865 | 0.495745 |
| R8–R13 (+control) | 36 | 0.490286 | 0.496524 |

El margen F1 entre elegido y todos es 0.000036: empate práctico. F0 no debe usarse para cambiar la elección. El plan elegido de R13 incluye 13 del pool reproducido y 23 configuraciones R10–R13 (excluye las 12 nuevas de R8/R9), no todas las nuevas familias. Los R6 reproducidos no son idénticos por hardware/semilla y no deben pisar originales. La comparación promedio simple de 13 vs adaptativo: F1 0.4947 vs 0.49294; F0 0.4917 vs 0.49243. Ninguno domina ambos folds; estudiar regularización y diversidad. El promedio simple no usa etiquetas para ajustar pesos; menos riesgo de selección.

## Revisión metodológica y código
- `train/exp_r12.py`: forward con purga 24 h, estadísticos y sesgo solo train, SWA predefinida. Predice WRF en unidades físicas. Preprocesa test incluso en CV, aunque no lo usa para ajustar el modelo. `exp_r14.py` evita abrir test en CV. Los futuros lags GFS son permitidos como contexto del pronóstico conocido; no equivalen a predicción causal de observaciones.
- `train/maestro.py`: teacher del mismo fold predice su propio train, NaN fuera de train. No fuga a validación si los checkpoints realmente son forward; sí existe dependencia in-sample del maestro, por lo que cross-fit dentro de train es una hipótesis posterior. R14 verifica cobertura completa de teacher en train y NaN fuera.
- `train/adaptativo_r7.py` ignora prefijos R8+; `adaptativo_r8.py` solo incluye n_, r6_, r8+ y puede mezclar nombres reproducidos/originales si se ejecuta sin separación. R14 usa identificadores `repro:` y paths separados, exige timestamps exactos y DONE.
- `analysis/regimen_val.py` calcula tercil de todo train y abre test para diagnóstico, no usa etiquetas WRF test. R14 fija umbral F2 train. No usar los scores de subgrupos como reemplazo de validación global.
- `propuesta_riesgo` difiere solo en README y app; añade QuemaSegura, FFWI, VPD, HDW superficial, ventana temporal y desacuerdo. `app/quema_segura.py` usa cinco familias (siete checkpoints, tres semillas U-Net promediadas), NO el plan R13 de 36 miembros. Constantes Kaggle de R13 no son score de ese ensamble compacto. La guía oficial exige mismos pesos de una submission final y producto; hay que evaluar/subir el compacto si se decide usarlo, o integrar campeón completo. FFWI/umbrales de seguridad son preliminares; desacuerdo no es probabilidad calibrada. No mezclar incendios con AndesWindow AI sin decisión del equipo. Reutilizar backend/modelo si conviene.

## R14: plan y criterios
Ver LEEME_RONDA14.md. Fase previa integra sin entrenamiento: 86 R6 originales + nuevos R8–R13 disponibles; reproduce R13 únicamente con su procedencia; grupos por familia, sustitución 1:1, compacto5. Pesos uniformes, variable, hora/altura y régimen (4 sectores binarios fuerte/del este; no multiplicación de los tres ejes). Priors por miembro/familia, contracción fuerte. F2 ajuste y F1 selección; F0 se calcula después del bloqueo de selección. El F1 de un campeón congelado ajustado con F2+F1 es retrospectivo y no se compara como si fuera prospectivo. R14 tiene muchos ensayos; riesgo de múltiples comparaciones, por lo que las ganancias individuales requieren controles de semillas y mejora media+F1, y el ensamble necesita evidencia adicional. No promocionar automáticamente.

Arquitecturas: cabeza multiplicativa, FiLM, día completo 24h (GRU bidireccional/conv temporal sobre GFS conocido), proyección 2D de flujo penalizada y regresión local, destilación multiarquitectura con alpha 0.3, U-Net ConvNeXt, maestro solo viento, 14 controles emparejados. Las restricciones son hipótesis y la proyección no es conservación de masa 3D. 76 configuraciones y 228 corridas; 306 con R7 pendiente. Modelos se guardan con contrato de inferencia y stats; no se han probado con datos oficiales ni CUDA.

## Siguientes hipótesis si R14 no aporta
1. Validación temporal adicional con fechas de primavera, ventanas móviles y simulación de shift dentro de train. No llamar a fechas ya empleadas en entrenamiento un holdout independiente; diseñar nuevos entrenamientos con separación explícita.
2. Stacking CNN con maestro cross-fit en más días OOF: R4/R5 corrector tabular casi no mejoró; no entrenar corrector sobre errores in-sample. Corrección regularizada por variable y validación temporal independiente de la optimización de pesos.
3. Auto-supervisión con máscaras en GFS exclusivamente de train, contraste de estados diarios, luego fine-tuning de pequeñas familias. Control sin pretrain y dos semillas. Nunca usar GFS test como datos de entrenamiento por decisión del equipo.
4. Sustitución de familias y promedio jerárquico por semillas: un miembro conceptual = promedio de semillas, no multiplicar pesos libres. R14 prueba sustitución 1:1 sin virtualizar semillas todavía, y prior por familia. La virtualización jerárquica queda pendiente.
5. Distillation cross-fit y targets descompuestos por frecuencia: distinto de penalización multiescala ya descartada. Aprender estructura predecible conservando supervisión real; comparar con maestro fijo.
6. Predicción probabilística para producto solo tras calibrar cobertura/CRPS sobre validación temporal. El desacuerdo no es incertidumbre calibrada. No gastar GPU en difusión para RMSE hasta tener hipótesis concreta.

Referencia científica externa para la línea física: Dujardin y Lehning (2022), Wind-Topo, DOI 10.1002/qj.4265; Windmapper, DOI 10.1029/2022WR032683. No se copiaron pesos ni datasets externos. Las referencias justifican hipótesis, no garantizan rendimiento en esta tarea.
