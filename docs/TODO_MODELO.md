# TODO del modelo (actualizado tras R13)

Ideas pendientes, para no perderlas. Contexto y números en [INVESTIGACION_R8_R9.md](INVESTIGACION_R8_R9.md) §5.

## Reglas para no sobreajustar (valen para todo lo de abajo)

- **Elegir solo con F1.** F0 es diagnóstico: se mira al final y no decide nada. No elegir por el leaderboard público.
- **Pools y reglas fijos antes de ver resultados.** Por ejemplo, qué modelos entran al maestro o qué α se usa.
- **Contar las comparaciones.** Mientras más configuraciones probamos, más fácil es que una gane en F1 por suerte. Una idea se promueve solo si:
  - mejora la media de los 3 folds **y** F1;
  - el signo se repite en varias familias o semillas.
- **Descontar la semilla.** Varía ±0.0025 por modelo (R11: MoE destilado α 0.5 dio 0.4812 o 0.4764). Una ganancia menor a eso, en una sola corrida, es ruido.
- **No reemplazar al campeón** sin evidencia en el ensamble adaptativo (F2 ajuste, F1 selección, F0 diagnóstico).

## 1. Prioridad alta: barato y con evidencia

- [x] **3 semillas de `r12_moe_unet_distill`** (R13). Media de las corridas 0.4887 ± 0.0009. **El promedio de las 3 predicciones da 0.4956, +0.007 sobre una semilla.**
- [ ] **Semillas de los demás miembros fuertes del ensamble.** Promediar semillas dio +0.007 en un modelo. Si cada miembro del ensamble entra como promedio de 2–3 semillas, cada uno es más fuerte y menos ruidoso, con el mismo número de pesos.
  - Candidatos: `r11_moe_distill_a3`, `r11_dilated_distill`, `r11_pyramid_distill`, `r11_operator_distill` y lo que salga mejor en R12.
  - No es una hipótesis nueva. Sirve para separar la señal del ruido y tener miembros estables para el ensamble.
  - Promediar semillas reduce varianza y **no** sobreajusta, porque no elige nada.
- [ ] **Destilar todas las familias con α = 0.3.**
  - En R11 solo el MoE probó α 0.3 (0.4835, el mejor individual). Las demás familias usaron α 0.5.
  - La curva fue monótona en el MoE (0.7 → 0.4782, 0.5 → 0.4812/0.4764, 0.3 → 0.4835). R12 prueba α 0.1.
  - R12: α 0.1 ≈ α 0.3 (0.4834 contra 0.4835), así que la curva se aplana. Usar α 0.3.
- [ ] **U-Net ConvNeXt + destilación en las otras familias.** En R12 fue el mejor modelo (0.4898). Probar si la U-Net como etapa fina también mejora operador, dilated y pyramid destilados: más diversidad y miembros fuertes para el ensamble con reemplazo.
- [ ] **Maestro con los pesos del ensamble adaptativo**, en lugar del promedio simple.
  - Para el fold f, los pesos deben ajustarse **solo con datos anteriores a f** (validación anidada). Si no, hay fuga.
  - R12: `r12_moe_born2` ≈ α 0.3 (0.4832), la 2.ª generación no sumó. **Prioridad baja.**

- [ ] **Ensamble con reemplazo, no con suma.**
  - Agregar los destilados al pool no mejoró el ensamble: con 37 miembros F1 bajó −0.0002 (INVESTIGACION §5.5).
  - Regla fijada de antemano: cada miembro del pool R6aprox se cambia por su versión destilada si existe, y el número de miembros se mantiene. Menos pesos que ajustar es menos sobreajuste.
  - Alternativa: subir la regularización (`local_lam`) cuando hay más de ~25 miembros.

- [x] **¿Por qué F0 no predijo el LB?** El modelo único dio 0.49606 (F0 0.4907). La ventaja del promedio crece fuera de muestra (INVESTIGACION §5.8).
- [ ] **Diversidad antes que fuerza individual.** Para el ensamble, preferir familias distintas (ridge, operador, warp, GNN, analogs...) sobre más destilados del mismo pool.
- [ ] **Promedio simple contra pesos adaptativos.** En F1, el promedio simple del pool de 13 (0.4947) le gana a los pesos adaptativos (0.4929). Probar el promedio simple, o pesos solo por variable, sobre pools diversos fijados por regla.
- [ ] **Validación "tipo test" como segundo criterio.** Horas de F0/F1 con GFS fuerte del este (`analysis/regimen_val.py`; 69% del test, 25% del train). Una idea que gana en F1 pero pierde ahí es sospechosa. No reemplaza a F1, porque son pocas horas.
- [ ] **Producto con ensamble chico + confianza.** 3–5 modelos diversos con promedio simple. El desacuerdo entre ellos se muestra como indicador de confianza.

## 2. Pendiente de la lista de investigación

- [ ] **P3, pesos del ensamble por régimen de viento.** *Sube de prioridad tras §5.8.* El test es 75% viento fuerte y 82% del este; el train, 33% fuerte.
  - Pesos distintos según sector × velocidad del GFS, que es conocido en el test.
  - Riesgo de sobreajuste: muchos pesos con pocas horas por régimen. Usar pocos regímenes y regularizar hacia los pesos globales.
- [ ] **P4, latente del día (FiLM).** El WRF se reinicia a las 00 UTC: cada corrida diaria es una unidad. Un vector por día, calculado del GFS del día, modula la red.

## 3. Para después: lo descartado a propósito por ahora

- [ ] **Usar el GFS del test sin sus etiquetas** (pseudo-etiquetado / auto-entrenamiento). Es lo que más ayudaría con el cambio de régimen, porque el modelo vería las entradas de viento fuerte del este.
  - **Antes de nada: revisar las reglas** (Kaggle *Rules* y bases del hackathon) para ver si se permite usar las entradas del test en el entrenamiento. Hoy decidimos no tocar el test.
  - **Validación sin tocar el test:** simular lo mismo en la CV. Para el fold f, se usa el GFS del propio fold f, sin etiquetas, como "test no etiquetado": el maestro lo predice y el alumno entrena también con esas pseudo-etiquetas. Se mide en las etiquetas reales del fold. Si no mejora F1 de esta forma, no se usa en el test.
  - Riesgo: el alumno copia los errores del maestro en el régimen nuevo, justo donde el maestro es peor. Mezclar con α y limitar el peso de las pseudo-etiquetas.
- [ ] **Datos externos.**
  - Un DEM más fino (SRTM 30–90 m) para el relieve sub-celda.
  - ERA5 como entrada adicional.
  - **Revisar las reglas primero**: muchas competencias prohíben datos externos o piden declararlos. El producto también tendría que conseguirlos en tiempo real (ERA5 llega con días de retraso: para el producto, no sirve).
- [ ] **Modelos generativos o difusión.** Baja prioridad. Dan campos realistas y ensambles probabilísticos, pero no bajan el RMSE: el RMSE premia la media, no una muestra. Solo si el producto necesita escenarios o incertidumbre.

## Ya descartado con evidencia (no repetir sin hipótesis nueva)

| Idea | Resultado |
|---|---|
| Recalibrar la magnitud del viento | −0.001 |
| Sx, orografía explícita, relieve ampliado, ponderación por régimen como modelos individuales | Peores solos; útiles solo como diversidad en el ensamble |
| Varianza temporal del GFS (`dstd`) | −0.004 |
| Pérdida multiescala | −0.004 |
