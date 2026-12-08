# Reporte del producto · BurrosMX

**Integrantes:** Jayme Said Barbosa Hernandez · Guillermo Carreto Sánchez · Aishlinn Ivette Samperio Ortiz · Samuel Soriano Chavez
**Producto:** AndesGuard AI (Senda + AndesSAR). Se ejecuta en local; ver el [README](README.md#ejecutar-en-local).
**Video pitch:** ⏳ Pendiente

> **⏳ Pendiente: los checkpoints de FUSION41.** El modelo enviado a Kaggle es INIT53: el ensamble FUSION41 más unos correctores. Los correctores ya están en el repo y el comparador de la app ya muestra INIT53 con el histórico del 15 de julio de 2024. Para el pronóstico en vivo faltan los checkpoints de FUSION41 ([models/README.md](models/README.md#modelo-final-pendiente)). Mientras tanto, el pronóstico en vivo usa el R13 compacto, un modelo provisional que **no** es el que se envió a Kaggle.

---

## 1. ¿Qué modelo o arquitectura usaron?

Un ensamble de redes que pasa del GFS de 17 × 13 celdas (~27 km) a la grilla WRF de 70 × 35 celdas (3 km). Predice las 4 variables: humedad relativa, temperatura y viento U y V. La entrada son las horas t−2, t−1 y t del GFS, más el relieve de `static.npz`. Todo se entrenó solo con los datos oficiales, con validación por corte temporal.

El modelo que usa la app hoy es el **R13 compacto**: 7 redes de 5 familias, combinadas con el promedio de las familias.
- U-Net destilada, con 3 semillas;
- operador destilado;
- red dilatada;
- red piramidal;
- red con warp y orografía.

| | |
|---|---|
| Arquitectura (modelo de Kaggle) | INIT53: ensamble neuronal FUSION41 más correctores congelados (mezcla local a las 00 UTC; corrección espectral del 5 % en U y V el resto de horas). ⏳ Detalle de FUSION41 |
| Parámetros / tamaño de los pesos | R13 compacto: 6,8 M parámetros, 34 MB. Modelo de Kaggle: ⏳ |
| Score en el leaderboard público | **0,52746** (INIT53) |
| Score en tu validación local | ⏳ Pendiente (del mismo modelo) |
| Tiempo de inferencia (24 h de pronóstico) y hardware | R13 compacto: ~1,2 s en CPU, sin GPU, con ~450 MB de RAM. Modelo de Kaggle: ⏳ |

## 2. ¿Para quién es y qué problema le resuelve?

**Senderistas que visitan la Cordillera Blanca desde Huaraz.** Hoy eligen la ruta y la hora de salida con apps de clima globales. Esas apps dan un solo valor para una celda de ~27 km que mezcla el valle de Huaraz (3 050 m) con lagunas a más de 4 500 m. Con Senda deciden **a qué ruta ir y a qué hora salir**: ven la temperatura mínima y el viento máximo que tendrán en cada tramo, a la hora en que pasarán por ahí. Además saben cómo llegar y a qué hora estarán de vuelta.

**Rescatistas.** Cuando llega un SOS, hoy reciben un punto y nada más. Con AndesSAR reciben en tiempo real:
- la ubicación y la ruta;
- el plan de salida;
- el pronóstico del modelo en el lugar para las próximas horas;
- las excursiones que no volvieron a tiempo, aunque el teléfono ya no tenga señal.

Con eso **priorizan y planifican la búsqueda** por sectores, según el clima de cada uno.

## 3. ¿Cuál es la propuesta de valor del producto?

Saber cuándo salir y qué esperar en cada tramo del sendero, con un pronóstico que ve la montaña. El GFS solo no la ve. En los 7 días que revisamos, el ranking con solo GFS recomendó siempre el Mirador de Parón. Fueron 4 días del pronóstico del 8 de diciembre de 2026 y 3 del histórico de julio de 2024. Con el modelo de 3 km, Parón quedó último o penúltimo esos 7 días: el modelo estima allí, en promedio, **8 °C menos** que el GFS (−7,8 °C en vivo y −8,1 °C en el histórico). En Laguna 69 la diferencia es de −5,7 °C. Para el rescatista, el valor está en el tiempo ganado: el SOS llega con contexto y con el clima del lugar.

## 4. ¿Por qué tu producto es diferente a algo usual?

No es un mapa con el pronóstico: usa la salida del modelo para **decidir**.

- **Por tramo y a la hora de paso:** la app calcula a qué hora pasarás por cada tramo y toma el clima de esa celda de 3 km en ese momento.
- **Contra lo obvio:** cada recomendación muestra lo que elegirías solo con GFS («Lo que GFS no ve»), así el usuario ve qué cambia el modelo.
- **Prevención y rescate conectados:**
  - el plan de salida que deja Senda permite que AndesSAR detecte excursiones vencidas;
  - el SOS llega con el pronóstico del modelo en el lugar;
  - las misiones se ligan al SOS y a la ruta.
- **Funciona en el cerro:** la app se instala (PWA) y los mapas, las rutas y el seguimiento siguen funcionando sin conexión.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **Entrada:** el servidor (`app/senderismo.py`) descarga el GFS actual de NOAA vía la API de Open-Meteo en la grilla de 0,25° del reto. Lo guarda en caché y lo renueva cada 2 h.
2. **Inferencia:** el modelo activo de `models/registry.json` predice 72 h de la grilla de 3 km en CPU. El servicio verifica los sha256 de pesos y código antes de cargarlo.
3. **Senda:** cada punto del sendero toma su celda de 3 km a la hora de paso. Con eso, la app ordena las salidas y los destinos por frío y viento, y arma el pronóstico por tramo y el informe imprimible. Solo propone salidas posibles con el transporte de cada ruta y, de octubre a abril, evita las tardes, cuando suelen formarse tormentas que el modelo no pronostica.
4. **AndesSAR:**
   - el pronóstico de las próximas 12 h en el lugar de cada SOS;
   - el tramo más expuesto de la ruta;
   - capas del modelo y de GFS sobre el mapa;
   - estadísticas por sector de búsqueda, con la diferencia modelo − GFS;
   - ventanas en que un equipo puede operar según sus límites.

**Alrededor del modelo:**
- Supabase: cuentas, grupos, SOS y misiones en tiempo real, con permisos por fila;
- OpenStreetMap: senderos y caminos de acceso;
- Sentinel-2 y Copernicus DEM: mapa 3D;
- OSRM: ruta en vehículo hasta el inicio del sendero.

## 6. Limitaciones y próximos pasos

- **Validación:** el R13 compacto no tiene una validación propia frente a WRF. Por eso la app muestra siempre el GFS al lado y no presenta el modelo como «más preciso». Al subir el modelo de Kaggle, se agregarán su score y su validación local.
- **Variables:** el modelo solo predice temperatura, humedad y viento medio. Lluvia, tormentas eléctricas, ráfagas y nieve quedan fuera; la app lo dice en cada pantalla.
- **Zona:** la grilla cubre la Cordillera Blanca. Fuera de ella, el SOS usa el GFS y lo indica.
- **Resolución:** 3 km sigue siendo grueso para un sendero; varios tramos caen en la misma celda.
- **Producto:**
  - AndesSAR es un prototipo, no conectado con los servicios de emergencia;
  - el GPS con la pantalla apagada necesita la app nativa: el proyecto Android con Capacitor ya existe, falta el plugin de GPS en segundo plano;
  - la app móvil necesita el servidor publicado para el pronóstico.
- **Con más tiempo:**
  - validar con estaciones meteorológicas locales;
  - agregar más rutas y la precipitación;
  - enviar avisos automáticos al rescatista cuando una excursión vence.
