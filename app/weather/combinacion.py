"""Estrategias de combinación de miembros, desacopladas de la carga de pesos (adaptadores).

Cada estrategia recibe las predicciones YA calculadas de los miembros, en unidades físicas, (n,70,35,4) con
RH %, T K, U y V m/s y la fila 0 = sur, y devuelve (media, desv) con la misma forma.

Estado de cada estrategia (ver docs/MODEL_INTEGRATION.md):
  media_familias                  implementada y probada con el R13 compacto (paridad bit a bit con la fase 5).
  media_miembros, ponderada,
  por_variable                    implementadas y verificadas con pruebas sintéticas.
  adaptativa_hora_altura          reproduce `combine` de train/adaptativo_r4.py (planes R4–R13, p. ej.
                                  r8_final_plan.json); verificada con pruebas sintéticas frente a una copia literal
                                  de esa función. Sin pesos reales de esos miembros: pendiente de validación real.
  adaptativa_regimen_hora_altura  reproduce `combine` y `regimes` de train/adaptativo_r14.py (planes R14+); misma
                                  verificación y misma limitación.

`desv` es un indicador de desacuerdo entre familias o miembros, no una incertidumbre calibrada.
La versión de cada estrategia (`VERSION`) entra en la huella de inferencia: súbela solo si cambia el resultado
numérico (no por documentación), para no invalidar cachés sin necesidad.
"""
import numpy as np

VARS = ('RH', 'T', 'U', 'V')
N_HORAS_GRUPO, N_ZONAS, N_REGIMENES = 8, 3, 4


class ErrorCombinacion(ValueError):
    """Especificación de combinación inválida o incoherente con los miembros."""


def horas_utc(t): return np.array([int(str(k)[-2:]) for k in t])


def zonas_altura(dem, bordes=(1000, 3000)):
    """Banda de altura por celda (0: <1000 m, 1: 1000–3000 m, 2: ≥3000 m), como `zones` de adaptativo_r4."""
    return np.digitize(np.asarray(dem), list(bordes)).astype(int)


def regimenes_viento(X, umbral):
    """Régimen sinóptico de adaptativo_r14.regimes: viento medio GFS de X[:,6:11,4:9] (U,V);
    2·(|uv| > umbral) + (U < 0) -> 0..3."""
    u = np.asarray(X)[:, 6:11, 4:9, 2:4].mean((1, 2))
    return (2 * (np.linalg.norm(u, axis=1) > umbral) + (u[:, 0] < 0)).astype(int)


def _std_por_variable(preds, usados):
    """Desviación (población) entre los miembros usados en cada variable; `usados` (4,K) booleano."""
    P = np.stack(preds)
    out = np.empty(P.shape[1:], np.float32)
    for v in range(4):
        sel = P[usados[v], ..., v]
        out[..., v] = sel.std(0) if len(sel) else 0.0
    return out


def _pesos(spec, clave, forma, K, nombre):
    if clave not in spec: raise ErrorCombinacion(f'{nombre}: falta «{clave}».')
    w = np.asarray(spec[clave], float)
    if w.shape != forma + (K,): raise ErrorCombinacion(f'{nombre}: «{clave}» con forma {w.shape}, se esperaba {forma + (K,)}.')
    if not np.isfinite(w).all() or (w < 0).any(): raise ErrorCombinacion(f'{nombre}: pesos negativos o no finitos.')
    if not np.allclose(w.sum(-1), 1, atol=1e-6): raise ErrorCombinacion(f'{nombre}: los pesos de cada grupo deben sumar 1.')
    return w


def _sesgo(spec, forma, nombre, obligatorio):
    if 'bias' not in spec:
        if obligatorio: raise ErrorCombinacion(f'{nombre}: falta «bias».')
        return np.zeros(forma)
    b = np.asarray(spec['bias'], float)
    if b.shape != forma: raise ErrorCombinacion(f'{nombre}: «bias» con forma {b.shape}, se esperaba {forma}.')
    if not np.isfinite(b).all(): raise ErrorCombinacion(f'{nombre}: sesgo no finito.')
    return b


class Estrategia:
    """Base. `miembros` es la lista ordenada que indexa la última dimensión de los pesos."""
    nombre, VERSION, requiere = '', 1, ()           # requiere: 'familias', 'X', 'dem'

    def __init__(self, spec, miembros, familias=None):
        self.spec, self.miembros, self.familias = dict(spec), list(miembros), familias
        if len(set(self.miembros)) != len(self.miembros): raise ErrorCombinacion('Miembros duplicados en la combinación.')

    def usados(self):
        """(4,K) booleano: qué miembros intervienen en cada variable (especialistas -> False en RH/T)."""
        return np.ones((4, len(self.miembros)), bool)

    def identidad(self):
        """Parte de la especificación que cambia el resultado numérico (entra en la huella de inferencia)."""
        return dict(estrategia=self.nombre, version=self.VERSION, miembros=self.miembros,
                    **{k: v for k, v in self.spec.items() if k not in ('estrategia', 'descripcion', 'fuente', 'nota')})

    def combinar(self, preds, X=None, t=None, dem=None): raise NotImplementedError


class MediaFamilias(Estrategia):
    """R13 compacto: media de cada familia y media simple de las familias; desv = std entre familias."""
    nombre, requiere = 'media_familias', ('familias',)

    def __init__(self, spec, miembros, familias=None):
        super().__init__(spec, miembros, familias)
        if not familias: raise ErrorCombinacion('media_familias requiere «familias».')
        if sorted(m for ms in familias.values() for m in ms) != sorted(self.miembros):
            raise ErrorCombinacion('media_familias: las familias no cubren exactamente a los miembros.')

    def identidad(self):
        return dict(super().identidad(), familias={f: list(ms) for f, ms in self.familias.items()})

    def combinar(self, preds, X=None, t=None, dem=None):
        p = dict(zip(self.miembros, preds))
        # Misma expresión que EnsambleFamilias en las fases 1–5: no reordenar (paridad bit a bit).
        P = np.stack([np.mean([p[m] for m in ms], 0) for ms in self.familias.values()])
        return P.mean(0), P.std(0)


class MediaMiembros(Estrategia):
    """Media simple de todos los miembros; desv = std entre miembros."""
    nombre = 'media_miembros'

    def combinar(self, preds, X=None, t=None, dem=None):
        P = np.stack(preds)
        return P.mean(0), P.std(0)


class Ponderada(Estrategia):
    """Σ w_i·P_i con un peso global por miembro (w ≥ 0, Σw = 1); desv = std entre miembros con w > 0."""
    nombre = 'ponderada'

    def __init__(self, spec, miembros, familias=None):
        super().__init__(spec, miembros, familias)
        self.w = _pesos(spec, 'weights', (), len(self.miembros), self.nombre)

    def usados(self): return np.repeat((self.w > 0)[None], 4, 0)

    def combinar(self, preds, X=None, t=None, dem=None):
        out = np.zeros(preds[0].shape, np.float32)
        for p, w in zip(preds, self.w.astype(np.float32)):
            if w: out += p * w
        return out, _std_por_variable(preds, self.usados())


class PorVariable(Estrategia):
    """Pesos por variable `weights` (4,K) y sesgo opcional `bias` (4,). Permite especialistas: un miembro con peso 0
    en RH/T no aporta a esas variables (como los especialistas de viento R15/R16)."""
    nombre = 'por_variable'

    def __init__(self, spec, miembros, familias=None):
        super().__init__(spec, miembros, familias)
        self.w = _pesos(spec, 'weights', (4,), len(self.miembros), self.nombre)
        self.b = _sesgo(spec, (4,), self.nombre, False)
        self.recortar = bool(spec.get('recortar_rh', False))

    def usados(self): return self.w > 0

    def combinar(self, preds, X=None, t=None, dem=None):
        out = np.broadcast_to(self.b.astype(np.float32), preds[0].shape).copy()
        for i, p in enumerate(preds):
            ww = self.w[:, i].astype(np.float32)
            if np.any(ww): out += p * ww
        if self.recortar: out[..., 0] = out[..., 0].clip(0, 100)
        return out, _std_por_variable(preds, self.usados())


class AdaptativaHoraAltura(Estrategia):
    """Planes R4–R13 (adaptativo_r4.combine): pesos `weights` (8 grupos de hora UTC//3, 3 bandas de altura, 4 vars, K)
    y `bias` (8,3,4); bandas por `elevation_edges` (por defecto [1000, 3000]); RH recortada a 0–100."""
    nombre, requiere = 'adaptativa_hora_altura', ('dem',)
    BLOQUE = 12

    def __init__(self, spec, miembros, familias=None):
        super().__init__(spec, miembros, familias)
        self.w = _pesos(spec, 'weights', (N_HORAS_GRUPO, N_ZONAS, 4), len(self.miembros), self.nombre)
        self.b = _sesgo(spec, (N_HORAS_GRUPO, N_ZONAS, 4), self.nombre, True)
        self.bordes = tuple(spec.get('elevation_edges', (1000, 3000)))
        if len(self.bordes) != 2: raise ErrorCombinacion('elevation_edges debe tener 2 bordes (3 bandas).')

    def usados(self): return (self.w > 0).any((0, 1))

    def _grupos(self, X, t): return horas_utc(t) // 3, None

    def _w(self, g, r, ix, j): return self.w[g[ix], j]           # (len(ix), 4, K)

    def _b(self, g, r, ix, j): return self.b[g[ix], j]           # (len(ix), 4)

    def combinar(self, preds, X=None, t=None, dem=None):
        if dem is None: raise ErrorCombinacion(f'{self.nombre} requiere el DEM (static.npz).')
        n = len(preds[0]); g, r = self._grupos(X, t); zf = zonas_altura(dem, self.bordes).ravel()
        out = np.empty((n, 70, 35, 4), np.float32)
        for k in range(0, n, self.BLOQUE):
            ix = np.arange(k, min(k + self.BLOQUE, n)); tmp = np.zeros((len(ix), 2450, 4), np.float32)
            for j in range(N_ZONAS):
                pix = np.flatnonzero(zf == j)
                if not len(pix): continue
                tmp[:, pix, :] = self._b(g, r, ix, j)[:, None, :]
                W = self._w(g, r, ix, j)
                for i, p in enumerate(preds):
                    ww = W[..., i].astype(np.float32)
                    if np.any(ww): tmp[:, pix, :] += p[ix].reshape(len(ix), 2450, 4)[:, pix, :] * ww[:, None, :]
            out[ix] = tmp.reshape(len(ix), 70, 35, 4)
        out[..., 0] = out[..., 0].clip(0, 100)
        return out, _std_por_variable(preds, self.usados())


class AdaptativaRegimenHoraAltura(AdaptativaHoraAltura):
    """Planes R14+ (adaptativo_r14.combine): `weights` (4 regímenes, 8, 3, 4, K), `bias` (4,8,3,4) y `threshold`
    (umbral de viento del régimen, m/s). Requiere el GFS de entrada X."""
    nombre, requiere = 'adaptativa_regimen_hora_altura', ('dem', 'X')

    def __init__(self, spec, miembros, familias=None):
        Estrategia.__init__(self, spec, miembros, familias)
        K = len(self.miembros)
        self.w = _pesos(spec, 'weights', (N_REGIMENES, N_HORAS_GRUPO, N_ZONAS, 4), K, self.nombre)
        self.b = _sesgo(spec, (N_REGIMENES, N_HORAS_GRUPO, N_ZONAS, 4), self.nombre, True)
        if not isinstance(spec.get('threshold'), (int, float)): raise ErrorCombinacion(f'{self.nombre}: falta «threshold» numérico.')
        self.umbral = float(spec['threshold']); self.bordes = tuple(spec.get('elevation_edges', (1000, 3000)))

    def usados(self): return (self.w > 0).any((0, 1, 2))

    def _grupos(self, X, t):
        if X is None: raise ErrorCombinacion(f'{self.nombre} requiere el GFS de entrada.')
        return horas_utc(t) // 3, regimenes_viento(X, self.umbral)

    def _w(self, g, r, ix, j): return self.w[r[ix], g[ix], j]

    def _b(self, g, r, ix, j): return self.b[r[ix], g[ix], j]


ESTRATEGIAS = {c.nombre: c for c in (MediaFamilias, MediaMiembros, Ponderada, PorVariable, AdaptativaHoraAltura,
                                     AdaptativaRegimenHoraAltura)}


def crear(spec, miembros, familias=None):
    spec = spec or {'estrategia': 'media_familias'}
    nombre = spec.get('estrategia')
    if nombre not in ESTRATEGIAS:
        raise ErrorCombinacion(f'Estrategia de combinación desconocida: {nombre!r} (disponibles: {", ".join(ESTRATEGIAS)}).')
    return ESTRATEGIAS[nombre](spec, miembros, familias)
