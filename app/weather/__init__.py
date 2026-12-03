"""Servicio meteorológico de AndesGuard AI: GFS (Open-Meteo) -> modelo de Kaggle -> campos de 3 km reutilizables.

  from weather import servicio
  b, idx = servicio().ventana('vivo', inicio_utc, 72)     # b.ia[idx]: (72, 70, 35, 4) RH %, T K, U, V m/s

Requiere que app/ esté en sys.path (como al ejecutar app/senderismo.py o app/quema_segura.py).
"""
from .forecast import Bloque, DatosGFS, ModeloNoDisponible, ServicioMeteo, ServicioNoDisponible, servicio   # noqa: F401
from .inference import ErrorEntrada, ModeloMeteo, desde_registro, estatico               # noqa: F401
from .openmeteo import ProveedorError, ProveedorNoDisponible                             # noqa: F401
