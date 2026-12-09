"""Fase 6B: registro y manifiestos, adaptadores, estrategias de combinación, huella de inferencia, selección,
activación, rechazo, recuperación, separación de caché por modelo, identidad en las respuestas y corrección de
la trazabilidad del R13 compacto.

Los adaptadores y modelos sintéticos existen SOLO aquí (se registran en setUp y se retiran en tearDown); nunca
entran en models/registry.json."""
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from _comun import DATA, HAY_DATOS, ROOT, ClienteFalso, Reloj, config_prueba  # noqa: E402
from test_servicio import T0  # noqa: E402
from weather import activar as ACT, adaptadores as A, api as API, combinacion as K, manifiesto as M  # noqa: E402
from weather.forecast import ServicioMeteo  # noqa: E402
from weather.inference import (ActivacionRechazada, EnsambleFamilias, ModeloNoDisponible, ModeloNoRegistrado,  # noqa: E402
                               desde_registro)

HAY_ESTATICO = (DATA / 'static.npz').is_file()
CONTRATO = dict(entrada=M.CONTRATO['entrada'], salida=M.CONTRATO['salida'], contexto_temporal=dict(M.CONTEXTO_SERVICIO))
SHA_STATIC = M.sha256_archivo(DATA / 'static.npz') if HAY_ESTATICO else None


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---- adaptador sintético (solo pruebas) ------------------------------------------------------------------------
class Sintetico(A.Adaptador):
    """predecir = media espacial del GFS × escala por variable (pesos.npy) difundida a la grilla de 3 km."""
    nombre, estado = 'sintetico_prueba', 'implementado_probado'
    artefactos, dependencias = ('pesos.npy', 'stats.npz', 'args.json'), ('numpy',)
    cargas = 0

    def cargar(self, st, dev='cpu'):
        w = np.load(self.carpeta / 'pesos.npy', allow_pickle=False).astype(np.float32); Sintetico.cargas += 1

        class _Red:
            def predecir(_, X, t):
                return (np.broadcast_to(np.asarray(X, np.float32).mean((1, 2))[:, None, None, :], (len(X), 70, 35, 4)) * w).astype(np.float32)
        self.obj = _Red(); return self.obj


def fabricar(raiz, escalas=None, familias=None, combinacion=None, hashes=True, **extra):
    """Escribe los artefactos sintéticos en raiz/models/sint/<miembro>/ y devuelve el manifiesto (versión 2)."""
    escalas = escalas or {'a': 1.0, 'b': 0.9, 'c': 0.95}
    miembros = {}
    for n, e in escalas.items():
        d = Path(raiz) / 'models' / 'sint' / n; d.mkdir(parents=True, exist_ok=True)
        np.save(d / 'pesos.npy', np.full(4, e, np.float32)); (d / 'args.json').write_text(json.dumps(dict(escala=e)))
        np.savez(d / 'stats.npz', mu=np.zeros(4, np.float32))
        miembros[n] = dict(artefactos={f: dict(sha256=sha(d / f)) for f in ('pesos.npy', 'stats.npz', 'args.json')} if hashes else {})
    spec = dict(version_manifiesto=2, nombre='Sintético de prueba', estado='candidato', clase='ensamble',
                arquitectura=dict(adaptador='sintetico_prueba'), carpeta='models/sint', miembros=miembros,
                familias=familias or {n: [n] for n in escalas}, combinacion=combinacion or dict(estrategia='media_miembros'),
                datos_estaticos=dict(archivo='data/static.npz', sha256=SHA_STATIC), metricas_verificadas=None,
                validacion=dict(estado='pendiente'), activacion=dict(permitida=True), **CONTRATO)
    spec.update(extra)
    return spec


def autorizar(raiz, id, spec, **informe):
    """Autorización completa (fase 6C) para un modelo SINTÉTICO: escribe un informe operativo SIMULADO para su identidad
    actual en raiz/models/validaciones/ y lo enlaza con su sha256. `informe` sobrescribe campos del informe (para probar
    informes inválidos). No ejecuta inferencia: solo sirve para probar la política del registro."""
    spec = json.loads(json.dumps(spec)); v = EnsambleFamilias(id, spec, raiz=raiz, data_dir=DATA).version
    inf = dict(id=id, ok=True, errores=[], tipo='estatica+inferencia', model_version=v, validacion_operativa=True,
               inferencia=dict(ok=True, version=v), simulado_para_pruebas=True); inf.update(informe)
    d = Path(raiz) / 'models' / 'validaciones'; d.mkdir(parents=True, exist_ok=True)
    f = d / f'{v}.json'; f.write_text(json.dumps(inf))
    spec['activacion'] = dict(permitida=True, model_version_validada=v,
                              informe_operativo=dict(archivo=f'models/validaciones/{v}.json', sha256=sha(f)))
    return spec


class ConSintetico(unittest.TestCase):
    def setUp(self):
        A.ADAPTADORES['sintetico_prueba'] = Sintetico
        self.raiz = Path(tempfile.mkdtemp(prefix='andesguard-modelos-'))

    def tearDown(self):
        A.ADAPTADORES.pop('sintetico_prueba', None)
        shutil.rmtree(self.raiz, ignore_errors=True)

    def validar(self, spec, id='sint'): return M.validar(id, spec, self.raiz, DATA)

    def codigos(self, inf): return {e['codigo'] for e in inf.errores}

    def modelo(self, spec, id='sint'): return EnsambleFamilias(id, spec, raiz=self.raiz, data_dir=DATA)


# =============================================================================================================
class TestRegistroR13(unittest.TestCase):
    """Trazabilidad corregida: el activo es el R13 compacto, sin métricas propias; las históricas van aparte."""
    @classmethod
    def setUpClass(cls):
        cls.reg = json.loads((ROOT / 'models' / 'registry.json').read_text(encoding='utf-8'))
        cls.r13 = cls.reg['modelos']['r13']

    def test_identidad_inequivoca(self):
        self.assertEqual((self.reg['activo'], self.reg['anterior']), ('init53', 'r13')); self.assertEqual(self.r13['nombre'], 'R13 compacto')
        self.assertEqual(self.r13['estado'], 'provisional')
        self.assertEqual(len(self.r13['familias']), 5); self.assertEqual(len(self.r13['miembros']), 7)
        self.assertEqual(sum(len(v) for v in self.r13['familias'].values()), 7)
        self.assertEqual(self.r13['combinacion']['estrategia'], 'media_familias')

    def test_sin_metricas_propias_ni_kaggle(self):
        self.assertIsNone(self.r13['metricas_verificadas']); self.assertIsNone(self.r13['kaggle']['submission'])
        self.assertEqual(self.r13['validacion']['estado'], 'sin_validacion_supervisada')
        self.assertNotIn('metricas_declaradas', self.r13)

    def test_metricas_historicas_solo_en_la_referencia_separada(self):
        sin_ref = {k: v for k, v in self.r13.items() if k != 'referencia_historica'}
        texto = json.dumps(sin_ref)
        for x in ('0.50752', '0.4954', '0.495372', '0.49606'): self.assertNotIn(x, texto)
        ref = self.r13['referencia_historica']
        self.assertIn('NO SON MÉTRICAS DE ESTE MODELO', ref['advertencia'])
        self.assertEqual(ref['ensamble_r13_36_miembros']['lb_publico'], 0.50752)

    def test_hashes_declarados_coinciden_con_referencia_fase1(self):
        ref = json.loads((ROOT / 'app' / 'tests' / 'weather' / 'referencia_fase1.json').read_text(encoding='utf-8'))['checkpoints']
        for m, d in self.r13['miembros'].items():
            self.assertEqual(d['artefactos']['model.pt']['sha256'], ref[m]['sha256'], m)

    def test_registro_no_contiene_plantillas_ni_modelos_sin_artefactos(self):
        for i, s in self.reg['modelos'].items():
            self.assertFalse(s.get('plantilla')); self.assertNotEqual(s.get('estado'), 'plantilla')
            ms, _ = M.resolver(s, ROOT)
            for m in ms:
                for f in m.artefactos: self.assertTrue((m.carpeta / f).is_file(), f'{i}/{m.nombre}/{f}')

    @unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
    def test_validacion_estatica_r13_y_huella_de_pesos_legada(self):
        inf = M.validar('r13', self.r13, ROOT, DATA)
        self.assertTrue(inf.ok, inf.errores); self.assertEqual(inf.avisos, [])
        self.assertTrue(inf.comprobaciones['hashes_verificados'])
        m = EnsambleFamilias('r13', self.r13, data_dir=DATA)
        self.assertEqual(m.version_pesos(), 'r13-2a08b3eb4286')            # identidad de las fases 1–5
        self.assertRegex(m.version, r'^r13-[0-9a-f]{12}$'); self.assertNotEqual(m.version, m.version_pesos())

    @unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
    def test_r13_autorizado_con_la_validacion_operativa_real_de_6c(self):
        act = self.r13['activacion']
        self.assertIs(act['permitida'], True); self.assertEqual(act['model_version_validada'], 'r13-796695d7915f')
        self.assertEqual(EnsambleFamilias('r13', self.r13, data_dir=DATA).version, 'r13-796695d7915f')
        self.assertEqual(M.motivos_activacion(self.r13, 'r13-796695d7915f'), [])
        inf = json.loads((ROOT / act['informe_operativo']['archivo']).read_text(encoding='utf-8'))
        self.assertEqual((inf['tipo'], inf['model_version'], inf['validacion_operativa'], inf['inferencia']['ok']),
                         ('estatica+inferencia', 'r13-796695d7915f', True, True))
        self.assertEqual(inf['inferencia']['forma_salida'], [87, 70, 35, 4]); self.assertEqual(inf['inferencia']['no_finitos'], 0)
        self.assertEqual(ACT.activable(self.reg, 'r13', ROOT, DATA), (True, []))

    def test_plantilla_existe_y_se_rechaza(self):
        p = ROOT / 'models' / 'templates' / 'modelo_final.manifest.template.json'
        spec = json.loads(p.read_text(encoding='utf-8'))
        self.assertTrue(spec['plantilla'])
        inf = M.validar('plantilla', spec, ROOT, DATA)
        self.assertIn('plantilla', {e['codigo'] for e in inf.errores})


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestEstadoR13(unittest.TestCase):
    """GET /api/meteo/status con el registro real: no carga torch y refleja la trazabilidad corregida."""
    def test_status_sin_metricas_mal_atribuidas(self):
        cfg = config_prueba(); reloj = Reloj(T0)
        m = desde_registro(id='r13', respaldo='')
        r = API.estado_meteo(ServicioMeteo(cfg, cliente=ClienteFalso(reloj, cfg), modelo=m, reloj=reloj))
        md = r['model']
        self.assertIn('declared_metrics', md); self.assertIsNone(md['declared_metrics'])      # obsoleto, siempre null
        self.assertEqual((md['id'], md['name'], md['status']), ('r13', 'R13 compacto', 'provisional'))
        self.assertIsNone(md['verified_metrics']); self.assertIsNone(md['kaggle_submission'])
        self.assertEqual(md['validation_status'], 'sin_validacion_supervisada')
        self.assertEqual((md['families'], md['members'], md['combination'], md['adapters']), (5, 7, 'media_familias', ['corrida12']))
        self.assertEqual(md['weights_fingerprint'], 'r13-2a08b3eb4286'); self.assertEqual(md['fallback'], dict(used=False))
        self.assertFalse(md['loaded'])                                          # el status no carga el modelo
        fuera = json.dumps({k: v for k, v in md.items() if k != 'historical_reference'})
        self.assertNotIn('0.4954', fuera)
        self.assertNotIn('0.50752', fuera); self.assertIn('NO SON', md['historical_reference']['advertencia'])


# =============================================================================================================
@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestManifiestos(ConSintetico):
    def test_manifiesto_valido(self):
        inf = self.validar(fabricar(self.raiz))
        self.assertTrue(inf.ok, inf.errores)
        self.assertEqual(inf.comprobaciones['miembros_disponibles'], 3); self.assertTrue(inf.comprobaciones['hashes_verificados'])

    def test_archivo_faltante(self):
        spec = fabricar(self.raiz); (self.raiz / 'models' / 'sint' / 'b' / 'pesos.npy').unlink()
        inf = self.validar(spec)
        self.assertIn('artefactos_ausentes', self.codigos(inf)); self.assertEqual(inf.comprobaciones['miembros_disponibles'], 2)

    def test_hash_incorrecto(self):
        spec = fabricar(self.raiz); np.save(self.raiz / 'models' / 'sint' / 'a' / 'pesos.npy', np.full(4, 2.0, np.float32))
        self.assertIn('hash', self.codigos(self.validar(spec)))

    def test_sin_hash_es_error_en_esquema_v2_y_aviso_en_entrada_antigua(self):
        spec = fabricar(self.raiz, hashes=False)
        self.assertIn('sin_hash', self.codigos(self.validar(spec)))
        spec.pop('version_manifiesto')
        inf = self.validar(spec)
        self.assertNotIn('sin_hash', self.codigos(inf)); self.assertIn('sin_hash', {a['codigo'] for a in inf.avisos})

    def test_contrato_variables_unidades_orientacion(self):
        for lado, k, v in (('entrada', 'variables', ['T', 'RH', 'U', 'V']), ('salida', 'unidades', dict(RH='%', T='°C', U='m/s', V='m/s')),
                           ('salida', 'orientacion', dict(fila0='norte', col0='oeste')), ('entrada', 'forma', [17, 13, 5]),
                           ('salida', 'tiempo', 'YYYYMMDDHH local')):
            spec = fabricar(self.raiz); spec[lado] = dict(spec[lado], **{k: v})
            self.assertIn(f'{lado}_{k}', self.codigos(self.validar(spec)), (lado, k))

    def test_contexto_temporal_mayor_que_el_del_servicio(self):
        spec = fabricar(self.raiz, contexto_temporal=dict(pasado_h=48, futuro_h=15, init_h=12))
        self.assertIn('contexto_temporal', self.codigos(self.validar(spec)))

    def test_static_con_hash_distinto(self):
        spec = fabricar(self.raiz, datos_estaticos=dict(archivo='data/static.npz', sha256='0' * 64))
        self.assertIn('static_hash', self.codigos(self.validar(spec)))

    def test_familias_incoherentes_y_plan_invalido(self):
        self.assertIn('familias', self.codigos(self.validar(fabricar(self.raiz, familias={'f': ['a', 'b']}))))
        spec = fabricar(self.raiz, combinacion=dict(estrategia='ponderada', weights=[0.5, 0.4, 0.3]))
        self.assertIn('combinacion', self.codigos(self.validar(spec)))
        self.assertIn('combinacion', self.codigos(self.validar(fabricar(self.raiz, combinacion=dict(estrategia='inventada')))))

    def test_adaptador_desconocido_y_dependencia_faltante(self):
        spec = fabricar(self.raiz); spec['arquitectura'] = dict(adaptador='no_existe')
        self.assertIn('adaptador', self.codigos(self.validar(spec)))
        spec = fabricar(self.raiz); spec['arquitectura'] = dict(adaptador='sintetico_prueba', dependencias=['modulo_que_no_existe_xyz'])
        self.assertIn('dependencias', self.codigos(self.validar(spec)))

    def test_manifiesto_externo_referenciado_desde_el_registro(self):
        spec = fabricar(self.raiz); p = self.raiz / 'models' / 'sint' / 'manifest.json'; p.write_text(json.dumps(spec))
        self.assertEqual(M.cargar_spec({'manifiesto': 'models/sint/manifest.json'}, self.raiz)['nombre'], 'Sintético de prueba')


class TestAdaptadores(unittest.TestCase):
    def test_compatibilidad_por_cargador(self):
        for cargador, nombre in A.POR_CARGADOR.items():
            self.assertEqual(A.crear('m', '/tmp', dict(cargador=cargador)).nombre, nombre)
        self.assertEqual(A.crear('m', '/tmp', dict(cargador='otro_modulo.Clase')).nombre, 'corrida_torch')
        with self.assertRaises(A.ErrorAdaptador): A.crear('m', '/tmp', {})

    def test_corrida12_es_el_unico_probado_y_declara_su_codigo(self):
        self.assertEqual({n for n, c in A.ADAPTADORES.items() if c.estado == 'implementado_probado'}, {'corrida12'})
        ad = A.crear('m', '/tmp', dict(adaptador='corrida12'))
        self.assertEqual(ad.codigo, A.CODIGO_R12); self.assertEqual(ad.cargador, 'modelo_r12.Corrida12')
        self.assertTrue(all(h is not None for h in A.hash_codigo(ad.codigo).values()))

    def test_corrida14_sin_modulo_en_esta_rama(self):
        ad = A.crear('m', '/tmp', dict(adaptador='corrida14'))
        if not A.modulo_disponible('modelo_r14'): self.assertIn('modelo_r14', ad.faltan_dependencias())
        self.assertIsNone(A.hash_codigo(['modelo_r14.py']).get('modelo_r14.py') if not (ROOT / 'modelo_r14.py').is_file() else None)

    def test_cpu_declara_dependencias_y_pickle(self):
        ad = A.crear('m', '/tmp', dict(adaptador='cpu_r6'))
        self.assertEqual(set(ad.faltan_dependencias()), {d for d in ('scipy', 'sklearn') if not A.modulo_disponible(d)})
        self.assertTrue(A.ADAPTADORES['cpu_r7'].usa_pickle); self.assertFalse(A.ADAPTADORES['cpu_r6'].usa_pickle)

    @unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
    def test_pickle_requiere_hash_y_autorizacion_explicita(self):
        d = Path(tempfile.mkdtemp()); m = d / 'models' / 'p' / 'm'; m.mkdir(parents=True)
        (m / 'args.json').write_text('{}'); (m / 'eof_state.joblib').write_bytes(b'x')
        base = dict(version_manifiesto=2, carpeta='models/p', combinacion=dict(estrategia='media_miembros'), **CONTRATO)
        cod = lambda spec: {e['codigo'] for e in M.validar('x', spec, d, DATA).errores}  # noqa: E731
        c = cod(dict(base, miembros={'m': dict(adaptador='cpu_r7')}))
        self.assertTrue({'pickle_sin_hash', 'pickle_no_autorizado'} <= c)
        art = {f: dict(sha256=sha(m / f)) for f in ('args.json', 'eof_state.joblib')}
        c = cod(dict(base, miembros={'m': dict(adaptador='cpu_r7', artefactos=art)}))          # con hash pero sin autorización
        self.assertIn('pickle_no_autorizado', c); self.assertNotIn('pickle_sin_hash', c)
        c = cod(dict(base, miembros={'m': dict(adaptador='cpu_r7', artefactos=art, permitir_pickle=True)}))
        self.assertFalse({'pickle_sin_hash', 'pickle_no_autorizado'} & c)
        with self.assertRaises(A.ErrorAdaptador): A.crear('m', m, dict(adaptador='cpu_r7')).cargar({}, 'cpu')   # nunca deserializa sin permiso


# =============================================================================================================
def _adaptativo_r4_combine(preds, t, z, w, b):
    """Copia LITERAL de train/adaptativo_r4.py::combine (rama ml/burrosmx-r16), con hour() de modelo.py en línea."""
    hour = lambda t: np.array([int(k[-2:]) for k in t])  # noqa: E731
    out = np.empty((len(t), 70, 35, 4), np.float32); hh = hour(t) // 3; zf = z.ravel()
    for start in range(0, len(t), 12):
        ix = np.arange(start, min(start + 12, len(t))); tmp = np.zeros((len(ix), 2450, 4), np.float32)
        for j in range(3):
            pix = np.flatnonzero(zf == j)
            if not len(pix): continue
            tmp[:, pix, :] = b[hh[ix], j][:, None, :]
            for i, p in enumerate(preds):
                ww = w[hh[ix], j, :, i].astype(np.float32)
                if np.any(ww): tmp[:, pix, :] += p[ix].reshape(len(ix), 2450, 4)[:, pix, :] * ww[:, None, :]
        out[ix] = tmp.reshape(len(ix), 70, 35, 4)
    out[..., 0] = out[..., 0].clip(0, 100)
    return out


def _adaptativo_r14(P, ts, X, q, z, w, b):
    """Copia LITERAL de train/adaptativo_r14.py::{wind, regimes, combine} (rama ml/burrosmx-r16)."""
    hour = lambda t: np.array([int(k[-2:]) for k in t])  # noqa: E731
    u = X[:, 6:11, 4:9, 2:4].mean((1, 2)); reg = (2 * (np.linalg.norm(u, axis=1) > q) + (u[:, 0] < 0)).astype(int)
    out = np.empty((len(ts), 70, 35, 4), np.float32); hh = hour(ts) // 3
    for k in range(0, len(ts), 8):
        ix = np.arange(k, min(k + 8, len(ts))); tmp = np.empty((len(ix), 2450, 4), np.float32)
        for j in range(3):
            pix = np.flatnonzero(z.ravel() == j); tmp[:, pix, :] = b[reg[ix], hh[ix], j, None, :]
            for i, p in enumerate(P): tmp[:, pix, :] += p[ix].reshape(len(ix), 2450, 4)[:, pix, :] * w[reg[ix], hh[ix], j, :, i][:, None, :].astype(np.float32)
        out[ix] = tmp.reshape(-1, 70, 35, 4)
    out[..., 0] = out[..., 0].clip(0, 100); return out


class TestCombinacion(unittest.TestCase):
    def setUp(self):
        self.rng = rng = np.random.default_rng(7); self.K, self.n = 4, 30
        self.preds = [np.stack([rng.uniform(5, 100, (self.n, 70, 35)), rng.uniform(250, 300, (self.n, 70, 35)),
                                rng.normal(0, 4, (self.n, 70, 35)), rng.normal(0, 4, (self.n, 70, 35))], -1).astype(np.float32)
                      for _ in range(self.K)]
        self.miembros = [f'm{i}' for i in range(self.K)]
        self.t = np.array([f'20240715{h % 24:02d}' for h in range(self.n)])
        self.dem = rng.uniform(0, 6000, (70, 35))
        self.X = rng.normal(0, 6, (self.n, 17, 13, 4)).astype(np.float32)

    def simplex(self, *forma):
        w = self.rng.uniform(0, 1, forma + (self.K,)); w[w < 0.3] = 0; w[..., 0] += 1e-3
        return w / w.sum(-1, keepdims=True)

    def test_media_familias_igual_a_la_expresion_r13(self):
        fam = {'A': ['m0', 'm1', 'm2'], 'B': ['m3']}
        media, desv = K.crear(dict(estrategia='media_familias'), self.miembros, fam).combinar(self.preds)
        P = np.stack([np.mean(self.preds[:3], 0), np.mean(self.preds[3:], 0)])
        self.assertTrue(np.array_equal(media, P.mean(0))); self.assertTrue(np.array_equal(desv, P.std(0)))

    def test_media_familias_rechaza_familias_incompletas(self):
        with self.assertRaises(K.ErrorCombinacion): K.crear(dict(estrategia='media_familias'), self.miembros, {'A': ['m0']})
        with self.assertRaises(K.ErrorCombinacion): K.crear(dict(estrategia='media_familias'), self.miembros, None)

    def test_media_miembros(self):
        media, desv = K.crear(dict(estrategia='media_miembros'), self.miembros).combinar(self.preds)
        self.assertTrue(np.array_equal(media, np.stack(self.preds).mean(0))); self.assertTrue(np.array_equal(desv, np.stack(self.preds).std(0)))

    def test_ponderada(self):
        w = [0.5, 0.25, 0.25, 0.0]
        media, desv = K.crear(dict(estrategia='ponderada', weights=w), self.miembros).combinar(self.preds)
        esperado = 0.5 * self.preds[0] + 0.25 * self.preds[1] + 0.25 * self.preds[2]
        self.assertLess(float(np.abs(media - esperado).max()), 1e-3)
        self.assertTrue(np.allclose(desv, np.stack(self.preds[:3]).std(0)))         # el miembro con peso 0 no cuenta
        for malo in ([0.5, 0.5, 0.5, 0.0], [1.2, -0.2, 0, 0], [1, 0, 0]):
            with self.assertRaises(K.ErrorCombinacion): K.crear(dict(estrategia='ponderada', weights=malo), self.miembros)

    def test_por_variable_con_especialista_de_viento(self):
        w = np.array([[0.5, 0.5, 0, 0], [0.5, 0.5, 0, 0], [0.25, 0.25, 0.25, 0.25], [0, 0, 0.5, 0.5]])
        e = K.crear(dict(estrategia='por_variable', weights=w.tolist(), bias=[0, 0.5, 0, 0]), self.miembros)
        media, desv = e.combinar(self.preds)
        self.assertLess(float(np.abs(media[..., 0] - (self.preds[0][..., 0] + self.preds[1][..., 0]) / 2).max()), 1e-3)
        self.assertLess(float(np.abs(media[..., 1] - (0.5 + (self.preds[0][..., 1] + self.preds[1][..., 1]) / 2)).max()), 1e-3)
        self.assertTrue(np.allclose(desv[..., 0], np.stack(self.preds[:2])[..., 0].std(0)))      # especialistas fuera de RH
        self.assertTrue(np.allclose(desv[..., 2], np.stack(self.preds)[..., 2].std(0)))
        self.assertEqual(e.usados()[:, 2].tolist(), [False, False, True, True])

    def test_adaptativa_hora_altura_reproduce_adaptativo_r4(self):
        w, b = self.simplex(8, 3, 4), self.rng.normal(0, 0.5, (8, 3, 4))
        e = K.crear(dict(estrategia='adaptativa_hora_altura', weights=w.tolist(), bias=b.tolist(), elevation_edges=[1000, 3000]), self.miembros)
        media, _ = e.combinar(self.preds, t=self.t, dem=self.dem)
        ref = _adaptativo_r4_combine(self.preds, self.t, np.digitize(self.dem, [1000, 3000]), np.asarray(w), np.asarray(b))
        self.assertTrue(np.array_equal(media, ref))

    def test_adaptativa_regimen_reproduce_adaptativo_r14(self):
        w, b = self.simplex(4, 8, 3, 4), self.rng.normal(0, 0.5, (4, 8, 3, 4))
        e = K.crear(dict(estrategia='adaptativa_regimen_hora_altura', weights=w.tolist(), bias=b.tolist(), threshold=5.0), self.miembros)
        media, _ = e.combinar(self.preds, X=self.X, t=self.t, dem=self.dem)
        ref = _adaptativo_r14(self.preds, self.t, self.X, 5.0, np.digitize(self.dem, [1000, 3000]), np.asarray(w), np.asarray(b))
        self.assertTrue(np.array_equal(media, ref))
        self.assertEqual(set(K.regimenes_viento(self.X, 5.0)) <= {0, 1, 2, 3}, True)

    def test_adaptativas_validan_formas_y_requisitos(self):
        with self.assertRaises(K.ErrorCombinacion):
            K.crear(dict(estrategia='adaptativa_hora_altura', weights=self.simplex(8, 3, 4).tolist()), self.miembros)   # sin bias
        with self.assertRaises(K.ErrorCombinacion):
            K.crear(dict(estrategia='adaptativa_hora_altura', weights=self.simplex(8, 2, 4).tolist(), bias=np.zeros((8, 2, 4)).tolist()), self.miembros)
        with self.assertRaises(K.ErrorCombinacion):
            K.crear(dict(estrategia='adaptativa_regimen_hora_altura', weights=self.simplex(4, 8, 3, 4).tolist(),
                         bias=np.zeros((4, 8, 3, 4)).tolist()), self.miembros)                                        # sin threshold
        e = K.crear(dict(estrategia='adaptativa_hora_altura', weights=self.simplex(8, 3, 4).tolist(), bias=np.zeros((8, 3, 4)).tolist()), self.miembros)
        with self.assertRaises(K.ErrorCombinacion): e.combinar(self.preds, t=self.t)                                  # sin DEM

    def test_identidad_excluye_campos_documentales(self):
        a = K.crear(dict(estrategia='media_miembros', descripcion='x', fuente='y'), self.miembros).identidad()
        self.assertEqual(a, K.crear(dict(estrategia='media_miembros'), self.miembros).identidad())


# =============================================================================================================
@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestModeloYHuella(ConSintetico):
    def test_prediccion_y_carga_unica(self):
        m = self.modelo(fabricar(self.raiz)); X = np.full((3, 17, 13, 4), [60, 280, 1, -1], np.float32)
        t = np.array(['2024071500', '2024071501', '2024071502'])
        n0 = Sintetico.cargas; p = m.predecir(X, t); m.predecir(X, t)
        self.assertEqual(Sintetico.cargas - n0, 3)                              # 3 miembros, cargados una sola vez
        self.assertEqual(p.media.shape, (3, 70, 35, 4)); self.assertAlmostEqual(float(p.media[0, 0, 0, 1]), 280 * 0.95, 3)
        i = m.info(); self.assertEqual((i['combinacion'], i['adaptadores'], i['n_miembros']), ('media_miembros', ['sintetico_prueba'], 3))

    def test_carga_rechazada_si_un_artefacto_cambia_despues_de_construir(self):
        m = self.modelo(fabricar(self.raiz)); np.save(self.raiz / 'models' / 'sint' / 'c' / 'pesos.npy', np.full(4, 3.0, np.float32))
        with self.assertRaises(ModeloNoDisponible): m.cargar()

    def test_huella_cambia_solo_con_lo_que_afecta_a_la_prediccion(self):
        spec = fabricar(self.raiz); v0 = self.modelo(spec).version
        doc = dict(spec, descripcion='otra', nombre='otro', metricas_verificadas=dict(cv=0.5), kaggle=dict(submission='x'),
                   validacion=dict(estado='validado'), activacion=dict(permitida=False), referencia_historica={'a': 1})
        self.assertEqual(self.modelo(doc).version, v0)                                    # documentación/métricas: no invalida
        self.assertNotEqual(self.modelo(dict(spec, combinacion=dict(estrategia='ponderada', weights=[0.5, 0.25, 0.25]))).version, v0)
        self.assertNotEqual(self.modelo(dict(spec, familias={'f': ['a', 'b'], 'g': ['c']}, combinacion=dict(estrategia='media_familias'))).version, v0)
        np.save(self.raiz / 'models' / 'sint' / 'a' / 'pesos.npy', np.full(4, 1.5, np.float32))
        self.assertNotEqual(self.modelo(spec).version, v0)                                # pesos
        self.assertNotEqual(self.modelo(spec, id='otro').version.split('-', 1)[1], '')

    def test_huella_incluye_codigo_de_inferencia(self):
        (self.raiz / 'mi_red.py').write_text('X = 1\n')
        spec = fabricar(self.raiz); spec['arquitectura'] = dict(adaptador='sintetico_prueba', codigo=['mi_red.py'])
        v0 = self.modelo(spec).version
        (self.raiz / 'mi_red.py').write_text('X = 2\n')
        self.assertNotEqual(self.modelo(spec).version, v0)


# =============================================================================================================
@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestSeleccionActivacion(ConSintetico):
    def setUp(self):
        super().setUp()
        base = fabricar(self.raiz)
        roto = json.loads(json.dumps(base)); roto['miembros']['a']['artefactos']['pesos.npy']['sha256'] = '0' * 64
        R = self.raiz
        self.reg = dict(version_esquema=2, activo='a', anterior=None, modelos=dict(
            a=autorizar(R, 'a', base), b=autorizar(R, 'b', dict(base, combinacion=dict(estrategia='ponderada', weights=[0.6, 0.2, 0.2]))),
            roto=autorizar(R, 'roto', roto), plantilla=autorizar(R, 'plantilla', dict(base, plantilla=True, estado='plantilla')),
            no_autorizado=dict(autorizar(R, 'no_autorizado', base), activacion=dict(permitida=False))))
        self.ruta = self.raiz / 'registry.json'; self.ruta.write_text(json.dumps(self.reg))
        self._env = {k: os.environ.pop(k, None) for k in ('ANDESGUARD_MODEL', 'ANDESGUARD_MODEL_FALLBACK')}

    def tearDown(self):
        for k, v in self._env.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
        super().tearDown()

    def sel(self, **kw): return desde_registro(registro=self.ruta, raiz=self.raiz, data_dir=DATA, **kw)

    def test_seleccion_por_registro_id_y_variable_de_entorno(self):
        self.assertEqual(self.sel().id, 'a'); self.assertEqual(self.sel(id='b').id, 'b')
        os.environ['ANDESGUARD_MODEL'] = 'b'; self.assertEqual(self.sel().id, 'b')

    def test_modelo_no_registrado(self):
        with self.assertRaises(ModeloNoRegistrado) as c: self.sel(id='zzz')
        self.assertIsInstance(c.exception, KeyError); self.assertIsInstance(c.exception, ModeloNoDisponible)

    def test_rechazos_sin_respaldo_silencioso(self):
        for i in ('roto', 'plantilla', 'no_autorizado'):
            with self.assertRaises(ActivacionRechazada, msg=i): self.sel(id=i)
        os.environ['ANDESGUARD_MODEL'] = 'roto'
        with self.assertRaises(ActivacionRechazada): self.sel()                 # nunca cae al «activo» en silencio

    def test_respaldo_explicito_e_identificado(self):
        m = self.sel(id='roto', respaldo='a')
        self.assertEqual(m.id, 'a'); self.assertEqual(m.respaldo_de['solicitado'], 'roto'); self.assertIn('sha256', m.respaldo_de['motivo'])
        os.environ.update(ANDESGUARD_MODEL='roto', ANDESGUARD_MODEL_FALLBACK='a')
        m = self.sel(); self.assertEqual((m.id, m.respaldo_de['solicitado']), ('a', 'roto'))
        cfg = config_prueba(); reloj = Reloj(T0)
        r = API.estado_meteo(ServicioMeteo(cfg, cliente=ClienteFalso(reloj, cfg), modelo=m, reloj=reloj))
        self.assertEqual(r['model']['fallback'], dict(used=True, requested='roto', reason=m.respaldo_de['motivo']))
        self.assertIn('model_fallback', {w['code'] for w in r['warnings']})
        self.assertEqual(r['model']['id'], 'a')

    def test_activar_revertir_y_rechazo_no_toca_el_registro(self):
        self.assertEqual(ACT.activar('b', self.ruta, self.raiz, DATA)['activo'], 'b')
        reg = json.loads(self.ruta.read_text(encoding='utf-8')); self.assertEqual((reg['activo'], reg['anterior']), ('b', 'a'))
        antes = self.ruta.read_text(encoding='utf-8')
        for i in ('roto', 'plantilla', 'no_autorizado', 'zzz'):
            with self.assertRaises(ACT.ErrorActivacion, msg=i): ACT.activar(i, self.ruta, self.raiz, DATA)
        self.assertEqual(self.ruta.read_text(encoding='utf-8'), antes)
        self.assertEqual(ACT.revertir(self.ruta, self.raiz, DATA)['activo'], 'a')
        self.assertEqual(self.sel().id, 'a')
        e = ACT.estado(self.ruta, self.raiz, DATA)['modelos']
        self.assertEqual({k for k, v in e.items() if v['activable']}, {'a', 'b'})

    def test_revertir_sin_anterior(self):
        with self.assertRaises(ACT.ErrorActivacion): ACT.revertir(self.ruta, self.raiz, DATA)

    def poner(self, **modelos):
        reg = json.loads(self.ruta.read_text(encoding='utf-8')); reg['modelos'].update(modelos); self.ruta.write_text(json.dumps(reg))
        return self.ruta.read_bytes()

    def rechazado_en_todas_partes(self, i, texto=None):
        antes = self.ruta.read_bytes()
        with self.assertRaises(ACT.ErrorActivacion, msg=i) as c: ACT.activar(i, self.ruta, self.raiz, DATA)
        if texto: self.assertIn(texto, str(c.exception))
        with self.assertRaises(ActivacionRechazada, msg=i): self.sel(id=i)
        self.assertFalse(ACT.estado(self.ruta, self.raiz, DATA)['modelos'][i]['activable'])
        os.environ['ANDESGUARD_MODEL'] = i                                       # la variable no salta la política
        with self.assertRaises(ActivacionRechazada, msg=i): self.sel()
        os.environ.pop('ANDESGUARD_MODEL')
        self.assertEqual(self.ruta.read_bytes(), antes, i)                       # el registro no cambia

    def test_sin_campo_activacion_no_esta_autorizado(self):
        sin = {k: v for k, v in self.reg['modelos']['a'].items() if k != 'activacion'}
        self.poner(sin=sin, vacio=dict(sin, activacion={}))
        for i in ('sin', 'vacio'): self.rechazado_en_todas_partes(i, 'sin autorización explícita')

    def test_sin_evidencia_operativa_vinculada(self):
        a = self.reg['modelos']['a']; act = a['activacion']
        self.poner(solo_permitida=dict(a, activacion=dict(permitida=True)),
                   sin_informe=dict(a, activacion=dict(permitida=True, model_version_validada=act['model_version_validada'])),
                   informe_inexistente=dict(a, activacion=dict(act, informe_operativo=dict(archivo='models/validaciones/no.json', sha256='0' * 64))))
        self.rechazado_en_todas_partes('solo_permitida', 'sin evidencia operativa vinculada')
        self.rechazado_en_todas_partes('sin_informe', 'sin informe de validación operativa')
        self.rechazado_en_todas_partes('informe_inexistente', 'no disponible')

    def test_informe_alterado_estatico_o_fallido_no_autoriza(self):
        R = self.raiz; base = {k: v for k, v in self.reg['modelos']['a'].items() if k != 'activacion'}
        alterado = autorizar(R, 'alterado', base)
        f = R / alterado['activacion']['informe_operativo']['archivo']; f.write_text(f.read_text(encoding='utf-8').replace('"ok": true', '"ok": true '))
        self.poner(alterado=alterado,
                   estatico=autorizar(R, 'estatico', base, tipo='estatica', validacion_operativa=False, inferencia=None),
                   fallido=autorizar(R, 'fallido', base, ok=False, validacion_operativa=False, inferencia=dict(ok=False, error='x')))
        self.rechazado_en_todas_partes('alterado', 'no coincide con el sha256 autorizado')
        self.rechazado_en_todas_partes('estatico', 'no acredita una validación operativa exitosa')
        self.rechazado_en_todas_partes('fallido', 'no acredita una validación operativa exitosa')
        with self.assertRaises(M.RutaNoAutorizada): M.ruta_modelos(R, '../fuera.json', 'informe_operativo')

    def test_evidencia_de_otra_version(self):
        a = self.reg['modelos']['a']; otra = self.reg['modelos']['b']['activacion']   # informe real, pero de «b»
        self.poner(ajena=dict(a, activacion=otra), desfasada=dict(a, activacion=dict(a['activacion'], model_version_validada='a-000000000000')))
        self.rechazado_en_todas_partes('ajena', 'hay que volver a validar')
        self.rechazado_en_todas_partes('desfasada')

    def test_cambios_que_afectan_la_prediccion_anulan_la_autorizacion(self):
        from unittest import mock
        R = self.raiz; a = self.reg['modelos']['a']; v0 = self.sel(id='a').version
        self.poner(comb=dict(a, combinacion=dict(estrategia='ponderada', weights=[0.5, 0.3, 0.2])))
        self.rechazado_en_todas_partes('comb', 'hay que volver a validar')
        with mock.patch.object(M, 'VERSION_PREPROCESADO', M.VERSION_PREPROCESADO + 1):
            with self.assertRaises(ActivacionRechazada): self.sel(id='a')
        for f, nuevo in (('pesos.npy', lambda p: np.save(p, np.full(4, 1.7, np.float32))),
                         ('stats.npz', lambda p: np.savez(p, mu=np.ones(4, np.float32)))):
            p = R / 'models' / 'sint' / 'a' / f; viejo = p.read_bytes(); nuevo(p)
            reg = json.loads(self.ruta.read_text(encoding='utf-8')); reg['modelos']['a']['miembros']['a']['artefactos'][f]['sha256'] = sha(p)
            self.ruta.write_text(json.dumps(reg))               # hash declarado al día: la estática pasa, la autorización no
            self.assertTrue(M.validar('a', reg['modelos']['a'], R, DATA).ok)
            with self.assertRaises(ActivacionRechazada, msg=f) as c: self.sel(id='a')
            self.assertIn('volver a validar', str(c.exception))
            p.write_bytes(viejo); self.ruta.write_text(json.dumps(self.reg))
        (R / 'mi_red.py').write_text('X = 1\n')
        con_codigo = autorizar(R, 'cod', dict({k: v for k, v in a.items() if k != 'activacion'}, arquitectura=dict(adaptador='sintetico_prueba', codigo=['mi_red.py'])))
        self.poner(cod=con_codigo); self.assertEqual(self.sel(id='cod').id, 'cod')
        (R / 'mi_red.py').write_text('X = 2\n'); self.rechazado_en_todas_partes('cod', 'hay que volver a validar')
        self.assertEqual(self.sel(id='a').version, v0)

    def test_metadatos_de_autorizacion_no_cambian_la_identidad(self):
        a = self.reg['modelos']['a']; v0 = self.sel(id='a').version
        for act in ({}, dict(permitida=False), dict(a['activacion'], motivo='otro', fecha='2030-01-01', autorizado_por='x')):
            self.assertEqual(self.modelo(dict(a, activacion=act), id='a').version, v0)   # misma clave de caché

    def test_respaldo_explicito_tambien_debe_estar_autorizado(self):
        a = self.reg['modelos']['a']
        self.poner(resp_sin_evidencia=dict(a, activacion=dict(permitida=True)))
        with self.assertRaises(ActivacionRechazada): self.sel(id='roto', respaldo='resp_sin_evidencia')
        with self.assertRaises(ActivacionRechazada): self.sel(id='roto', respaldo='no_autorizado')
        os.environ.update(ANDESGUARD_MODEL='roto', ANDESGUARD_MODEL_FALLBACK='resp_sin_evidencia')
        with self.assertRaises(ActivacionRechazada): self.sel()

    def test_validacion_estatica_no_es_operativa(self):
        from weather.validar_modelo import validar_uno
        r = validar_uno('a', self.reg['modelos']['a'], raiz=self.raiz, data_dir=DATA)
        self.assertTrue(r['ok']); self.assertEqual(r['tipo'], 'estatica'); self.assertFalse(r['validacion_operativa'])
        self.assertEqual(r['model_version'], self.sel().version)                 # misma identidad que usará el servicio
        self.assertIsNone(validar_uno('roto', self.reg['modelos']['roto'], raiz=self.raiz, data_dir=DATA)['model_version'])
        # un informe solo estático, aunque sea real y de la misma identidad, no autoriza
        f = self.raiz / 'models' / 'validaciones' / 'estatico_real.json'; f.write_text(json.dumps(r))
        self.poner(est=dict(self.reg['modelos']['a'], activacion=dict(permitida=True, model_version_validada=r['model_version'],
                                                                     informe_operativo=dict(archivo='models/validaciones/estatico_real.json', sha256=sha(f)))))
        with self.assertRaises(ACT.ErrorActivacion): ACT.activar('est', self.ruta, self.raiz, DATA)


# =============================================================================================================
@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestServicioConModeloIntercambiable(ConSintetico):
    def servicio(self, spec, id='sint', cfg=None):
        cfg = cfg or config_prueba(); reloj = Reloj(T0)
        return ServicioMeteo(cfg, cliente=ClienteFalso(reloj, cfg), modelo=self.modelo(spec, id), reloj=reloj), cfg

    def test_cache_separada_por_modelo(self):
        s1, cfg = self.servicio(fabricar(self.raiz))
        b1 = s1.bloque('vivo', T0, 24)
        s2, _ = self.servicio(dict(fabricar(self.raiz), combinacion=dict(estrategia='ponderada', weights=[0.6, 0.2, 0.2])), cfg=cfg)
        s2.cliente = s1.cliente                                                 # mismo GFS en disco y mismo proveedor
        b2 = s2.bloque('vivo', T0, 24)
        self.assertNotEqual(b1.model_version, b2.model_version)
        self.assertEqual((s2.stats['inferencias'], s2.stats['bloque_cache_disco']), (1, 0))   # no reutiliza la del otro modelo
        self.assertFalse(np.array_equal(b1.ia, b2.ia))
        s3, _ = self.servicio(fabricar(self.raiz), cfg=cfg); s3.cliente = s1.cliente
        s3.bloque('vivo', T0, 24)
        self.assertEqual((s3.stats['inferencias'], s3.stats['bloque_cache_disco']), (0, 1))   # mismo modelo: disco

    def test_identidad_en_los_cuatro_endpoints(self):
        srv, _ = self.servicio(fabricar(self.raiz)); v = srv.modelo.version
        st = API.estado_meteo(srv)['model']
        self.assertEqual((st['id'], st['name'], st['model_version']), ('sint', 'Sintético de prueba', v))
        p = API.pronostico_puntos(dict(mode='vivo', points=[dict(id='h', latitude=-9.53, longitude=-77.53)], forecast_hours=6), srv)
        self.assertEqual(p['meta']['model_version'], v)
        g = API.grid_meteo({'mode': ['vivo'], 'variable': ['temperature_c']}, srv)
        self.assertEqual(g['meta']['model_version'], v)
        o, e, s, n = -77.6, -9.6, -77.5, -9.5
        sec = API.sectores_meteo(dict(mode='vivo', forecast_hours=3, sectors=[dict(id='s', geometry=dict(
            type='Polygon', coordinates=[[[o, e], [s, e], [s, n], [o, n], [o, e]]]))]), srv)
        self.assertEqual(sec['meta']['model_version'], v)

    def test_modelo_no_disponible_es_503(self):
        spec = fabricar(self.raiz); srv, _ = self.servicio(spec)
        (self.raiz / 'models' / 'sint' / 'b' / 'pesos.npy').unlink()
        with self.assertRaises(API.ErrorSolicitud) as c:
            API.pronostico_puntos(dict(mode='vivo', points=[dict(id='h', latitude=-9.53, longitude=-77.53)], forecast_hours=6), srv)
        self.assertEqual((c.exception.estado, c.exception.codigo), (503, 'model_unavailable'))
        self.assertIn('b', API.estado_meteo(srv)['model'].get('missing_weights', []))


# =============================================================================================================
@unittest.skipUnless(HAY_DATOS, 'requiere data/static.npz y data/test.npz')
class TestRegresionR13(unittest.TestCase):
    """El R13 compacto generalizado (adaptador corrida12 + media_familias) da EXACTAMENTE la expresión de las
    fases 1–5 sobre las predicciones reales de sus 7 miembros."""
    def test_media_familias_bit_a_bit_con_miembros_reales(self):
        from _comun import servicio_r13
        m = servicio_r13().modelo; m.cargar()
        z = np.load(DATA / 'test.npz'); i = int(np.flatnonzero(z['times'].astype(str) == '2024071500')[0])
        X, t = z['X'][i - 24:i + 6], z['times'].astype(str)[i - 24:i + 6]
        p = m.predecir(X, t)
        P = np.stack([np.mean([r.predecir(X, t) for r in rs], 0) for rs in m._redes.values()])
        self.assertTrue(np.array_equal(p.media, P.mean(0).astype(np.float32)))
        self.assertTrue(np.array_equal(p.desv, P.std(0).astype(np.float32)))
        self.assertEqual(m.version_pesos(), 'r13-2a08b3eb4286')


# =============================================================================================================
# Verificaciones finales previas a los commits de la fase 6B
# =============================================================================================================
CLAVES_MODELO_FASE5 = {'available', 'resolution_km', 'grid', 'id', 'model_version', 'loaded', 'load_s', 'families', 'members',
                       'declared_metrics'}


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestCompatibilidadAPI(ConSintetico):
    def test_status_conserva_todos_los_campos_de_la_fase5(self):
        cfg = config_prueba(); reloj = Reloj(T0)
        for modelo in (desde_registro(id='r13', respaldo=''), self.modelo(fabricar(self.raiz))):
            md = API.estado_meteo(ServicioMeteo(cfg, cliente=ClienteFalso(reloj, cfg), modelo=modelo, reloj=reloj))['model']
            self.assertTrue(CLAVES_MODELO_FASE5 <= set(md), CLAVES_MODELO_FASE5 - set(md))
            self.assertIsNone(md['declared_metrics'])
            for k in ('verified_metrics', 'validation_status', 'kaggle_submission', 'historical_reference', 'fallback', 'name'):
                self.assertIn(k, md)

    def test_modelo_meteo_minimo_sigue_funcionando_en_status(self):
        from _comun import ModeloFalso
        cfg = config_prueba(); reloj = Reloj(T0)
        md = API.estado_meteo(ServicioMeteo(cfg, cliente=ClienteFalso(reloj, cfg), modelo=ModeloFalso(), reloj=reloj))['model']
        self.assertTrue(CLAVES_MODELO_FASE5 <= set(md)); self.assertEqual(md['fallback'], dict(used=False))


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestIdentidadCompleta(ConSintetico):
    """La huella cambia con pesos, estadísticas, configuración, static.npz, código, preprocesado, adaptador y combinación."""
    def v(self, spec, data_dir=DATA): return EnsambleFamilias('sint', spec, raiz=self.raiz, data_dir=data_dir).version

    def test_cada_componente_que_afecta_a_la_prediccion(self):
        from unittest import mock
        spec = fabricar(self.raiz); v0 = self.v(spec); d = self.raiz / 'models' / 'sint' / 'a'
        np.savez(d / 'stats.npz', mu=np.ones(4, np.float32)); v1 = self.v(spec); self.assertNotEqual(v1, v0)      # estadísticas
        (d / 'args.json').write_text('{"escala": 1.0, "otra": 1}'); v2 = self.v(spec); self.assertNotEqual(v2, v1)  # configuración
        otro = self.raiz / 'datos'; otro.mkdir(); (otro / 'static.npz').write_bytes((DATA / 'static.npz').read_bytes() + b'\0')
        self.assertNotEqual(self.v(spec, otro), v2)                                                                # static.npz
        with mock.patch.object(M, 'VERSION_PREPROCESADO', M.VERSION_PREPROCESADO + 1): self.assertNotEqual(self.v(spec), v2)
        with mock.patch.object(Sintetico, 'VERSION', 2): self.assertNotEqual(self.v(spec), v2)                     # adaptador
        with mock.patch.object(K.MediaMiembros, 'VERSION', 2): self.assertNotEqual(self.v(spec), v2)               # estrategia
        self.assertEqual(self.v(spec), v2)

    def test_r13_documentacion_no_altera_la_identidad(self):
        r13 = json.loads((ROOT / 'models' / 'registry.json').read_text(encoding='utf-8'))['modelos']['r13']
        v0 = EnsambleFamilias('r13', r13, data_dir=DATA).version
        doc = json.loads(json.dumps(r13))
        doc.update(descripcion='x', nombre='y', estado='candidato', metricas_verificadas=dict(cv=1), referencia_historica=None,
                   kaggle=dict(submission='s'), validacion=dict(estado='validado'), origen={}, activacion=dict(permitida=False))
        for m in doc['miembros'].values(): m.update(semilla=99, parametros=0)
        self.assertEqual(EnsambleFamilias('r13', doc, data_dir=DATA).version, v0)


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestCacheEntreModelos(ConSintetico):
    def test_cambio_de_version_invalida_predicciones_y_conserva_el_gfs(self):
        import time
        cfg = config_prueba(cache_gracia_s=0); reloj = Reloj(T0); cli = ClienteFalso(reloj, cfg)
        s1 = ServicioMeteo(cfg, cliente=cli, modelo=self.modelo(fabricar(self.raiz)), reloj=reloj)
        b1 = s1.bloque('vivo', T0, 24); descargas = cli.stats['descargas']
        pred1 = s1.disco.ruta(f'pred_{s1.clave_bloque(s1.vivo_guardado())}'); self.assertTrue(pred1.exists())
        gfs = sorted(p.name for p in Path(cfg.cache_dir).glob('gfs_vivo_*.npz')); self.assertEqual(len(gfs), 1)
        viejo = time.time() - 60; os.utime(pred1, (viejo, viejo))
        m2 = self.modelo(dict(fabricar(self.raiz), combinacion=dict(estrategia='ponderada', weights=[0.6, 0.2, 0.2])))
        s2 = ServicioMeteo(cfg, cliente=cli, modelo=m2, reloj=reloj)
        b2 = s2.bloque('vivo', T0, 24)                                          # escribe y mantiene la caché
        self.assertEqual(cli.stats['descargas'], descargas)                      # el GFS guardado se reutiliza (sin descarga)
        self.assertNotEqual(b1.model_version, b2.model_version); self.assertEqual(s2.stats['inferencias'], 1)
        self.assertFalse(pred1.exists())                                         # predicción del modelo anterior invalidada
        self.assertEqual(s2.disco.stats['borrados_version_modelo'], 1)
        self.assertEqual(sorted(p.name for p in Path(cfg.cache_dir).glob('gfs_vivo_*.npz')), gfs)   # GFS intacto
        self.assertTrue(s2.disco.ruta(f'pred_{s2.clave_bloque(s2.vivo_guardado())}').exists())

    def test_bloques_en_memoria_no_se_comparten_entre_versiones(self):
        cfg = config_prueba(); reloj = Reloj(T0); cli = ClienteFalso(reloj, cfg)
        s = ServicioMeteo(cfg, cliente=cli, modelo=self.modelo(fabricar(self.raiz)), reloj=reloj)
        b1 = s.bloque('vivo', T0, 24)
        s._modelo = self.modelo(dict(fabricar(self.raiz), combinacion=dict(estrategia='ponderada', weights=[0.6, 0.2, 0.2])))
        b2 = s.bloque('vivo', T0, 24)
        self.assertNotEqual(b1.model_version, b2.model_version); self.assertEqual(s.stats['inferencias'], 2)


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestRespaldoEnEndpoints(ConSintetico):
    def test_todos_los_endpoints_identifican_el_modelo_que_genero_la_prediccion(self):
        base = fabricar(self.raiz)
        roto = json.loads(json.dumps(base)); roto['miembros']['a']['artefactos']['pesos.npy']['sha256'] = '0' * 64
        ruta = self.raiz / 'registry.json'
        ruta.write_text(json.dumps(dict(activo='roto', modelos=dict(roto=autorizar(self.raiz, 'roto', roto), resp=autorizar(self.raiz, 'resp', base)))))
        m = desde_registro(registro=ruta, raiz=self.raiz, data_dir=DATA, respaldo='resp')
        cfg = config_prueba(); reloj = Reloj(T0)
        srv = ServicioMeteo(cfg, cliente=ClienteFalso(reloj, cfg), modelo=m, reloj=reloj)
        v = m.version; self.assertTrue(v.startswith('resp-'))
        st = API.estado_meteo(srv)
        self.assertEqual((st['model']['id'], st['model']['model_version'], st['model']['fallback']['used'],
                          st['model']['fallback']['requested']), ('resp', v, True, 'roto'))
        p = API.pronostico_puntos(dict(mode='vivo', points=[dict(id='h', latitude=-9.53, longitude=-77.53)], forecast_hours=6), srv)
        g = API.grid_meteo({'mode': ['vivo'], 'variable': ['humidity_pct']}, srv)
        o, e, s_, n = -77.6, -9.6, -77.5, -9.5
        sec = API.sectores_meteo(dict(mode='vivo', forecast_hours=3, sectors=[dict(id='s', geometry=dict(
            type='Polygon', coordinates=[[[o, e], [s_, e], [s_, n], [o, n], [o, e]]]))]), srv)
        for r in (p, g, sec): self.assertEqual(r['meta']['model_version'], v)
        self.assertEqual(srv.bloque('vivo', T0, 6).model_version, v)       # bloque que consume /api/pronostico (modeloVersion)


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestRegistroAtomico(ConSintetico):
    def test_fallo_al_escribir_deja_el_registro_intacto_y_sin_temporales(self):
        from unittest import mock
        ruta = self.raiz / 'registry.json'
        ruta.write_text(json.dumps(dict(activo='a', anterior=None, modelos=dict(a=autorizar(self.raiz, 'a', fabricar(self.raiz)),
                                                                          b=autorizar(self.raiz, 'b', fabricar(self.raiz))))))
        antes = ruta.read_bytes()
        with mock.patch('weather.activar.os.replace', side_effect=OSError('disco lleno')):
            with self.assertRaises(OSError): ACT.activar('b', ruta, self.raiz, DATA)
        self.assertEqual(ruta.read_bytes(), antes); self.assertEqual(list(self.raiz.glob('.registry-*')), [])
        ACT.activar('b', ruta, self.raiz, DATA); self.assertEqual(list(self.raiz.glob('.registry-*')), [])
        with mock.patch('weather.activar.os.replace', side_effect=OSError('x')):
            with self.assertRaises(OSError): ACT.revertir(ruta, self.raiz, DATA)
        self.assertEqual(json.loads(ruta.read_text(encoding='utf-8'))['activo'], 'b')
        self.assertEqual(ACT.main(['--registro', str(ruta), 'no_existe']), 1)


@unittest.skipUnless(HAY_ESTATICO, 'requiere data/static.npz')
class TestSeguridad(ConSintetico):
    def cods(self, spec): return self.codigos(self.validar(spec))

    def test_carpetas_fuera_de_models_se_rechazan(self):
        for carpeta in ('../fuera', '/etc', 'data', 'models/../data'):
            self.assertIn('ruta_no_autorizada', self.cods(fabricar(self.raiz, carpeta=carpeta)), carpeta)
        spec = fabricar(self.raiz); spec['miembros']['a']['carpeta'] = '../../tmp'
        self.assertIn('ruta_no_autorizada', self.cods(spec))
        spec = fabricar(self.raiz); spec['miembros'] = {'../a': spec['miembros']['a']}; spec['familias'] = {'f': ['../a']}
        self.assertIn('ruta_no_autorizada', self.cods(spec))

    def test_enlace_simbolico_hacia_fuera_se_rechaza(self):
        spec = fabricar(self.raiz); ext = Path(tempfile.mkdtemp()) / 'pesos.npy'
        np.save(ext, np.full(4, 1.0, np.float32)); f = self.raiz / 'models' / 'sint' / 'a' / 'pesos.npy'
        f.unlink(); f.symlink_to(ext); spec['miembros']['a']['artefactos']['pesos.npy']['sha256'] = sha(ext)
        self.assertIn('ruta_no_autorizada', self.cods(spec))

    def test_manifiesto_y_codigo_fuera_de_lugar(self):
        with self.assertRaises(M.RutaNoAutorizada): M.cargar_spec({'manifiesto': '../registry.json'}, self.raiz)
        with self.assertRaises(M.RutaNoAutorizada): M.cargar_spec({'manifiesto': 'data/x.json'}, self.raiz)
        for cod in (['../evil.py'], ['/etc/passwd'], ['mi_red.txt']):
            spec = fabricar(self.raiz); spec['arquitectura'] = dict(adaptador='sintetico_prueba', codigo=cod)
            self.assertIn('ruta_no_autorizada', self.cods(spec), cod)

    def test_cargador_debe_ser_codigo_declarado_y_del_repositorio(self):
        spec = dict(version_manifiesto=2, carpeta='models/senderismo', miembros={'full_r8_warp_oro': json.loads(
            (ROOT / 'models' / 'registry.json').read_text(encoding='utf-8'))['modelos']['r13']['miembros']['full_r8_warp_oro']},
            combinacion=dict(estrategia='media_miembros'), datos_estaticos=dict(sha256=SHA_STATIC), **CONTRATO)
        spec['arquitectura'] = dict(adaptador='corrida_torch', cargador='json.JSONDecoder', codigo=['modelo.py'])
        self.assertIn('cargador_no_declarado', {e['codigo'] for e in M.validar('x', spec, ROOT, DATA).errores})
        spec['arquitectura'] = dict(adaptador='corrida_torch', cargador='json.JSONDecoder', codigo=['json.py'])
        c = {e['codigo'] for e in M.validar('x', spec, ROOT, DATA).errores}
        self.assertTrue({'codigo_ausente', 'cargador_otro_origen'} & c)
        spec['arquitectura'] = dict(adaptador='corrida12')
        self.assertEqual(M.validar('x', spec, ROOT, DATA).errores, [])

    def test_sin_hash_no_se_carga_ni_en_entradas_antiguas(self):
        spec = fabricar(self.raiz, hashes=False); spec.pop('version_manifiesto')
        self.assertTrue(self.validar(spec).ok)                                   # esquema antiguo: solo aviso
        with self.assertRaises(ModeloNoDisponible): self.modelo(spec).cargar()  # pero nunca se cargan sus pesos

    def test_torch_load_por_defecto_es_weights_only(self):
        import torch
        from unittest import mock
        A.torch_carga_segura()
        p = self.raiz / 'malo.pt'; torch.save({'x': Sintetico}, p)                # objeto arbitrario (clase) en el pickle
        with self.assertRaises(Exception): torch.load(p, map_location='cpu')     # rechazado por weights_only=True
        with mock.patch.dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1'):
            with self.assertRaises(A.ErrorAdaptador): A.torch_carga_segura()


if __name__ == '__main__':
    unittest.main()
