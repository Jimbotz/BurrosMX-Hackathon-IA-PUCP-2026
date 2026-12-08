// Prueba la migración y las políticas RLS en un Postgres embebido (PGlite), sin Supabase ni Docker.
// PGlite no es dependencia del proyecto: instálalo en una carpeta aparte y ejecuta desde ahí:
//   mkdir /tmp/pg && cd /tmp/pg && npm init -y && npm install @electric-sql/pglite@0.3
//   node <repo>/supabase/tests/rls.test.mjs
import { createRequire } from 'node:module'
import { readFileSync, readdirSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import assert from 'node:assert/strict'

const { PGlite } = await import(pathToFileURL(createRequire(`${process.cwd()}/`).resolve('@electric-sql/pglite')))
const dir = new URL('../migrations/', import.meta.url)
const migrations = readdirSync(dir).filter(f => f.endsWith('.sql')).sort().map(f => readFileSync(new URL(f, dir), 'utf8'))
const db = new PGlite()
// Lo mínimo de Supabase que usa la migración.
await db.exec(`
  create role anon; create role authenticated;
  create schema auth;
  create table auth.users (id uuid primary key, email text, raw_user_meta_data jsonb);
  create function auth.uid() returns uuid language sql stable as
    $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
  create publication supabase_realtime;
  grant usage on schema public, auth to anon, authenticated;
  alter default privileges in schema public grant all on tables to anon, authenticated;
`)
for (const sql of migrations) await db.exec(sql)

const ids = { A: 'a', B: 'b', C: 'c', D: 'd', R: 'e' }
for (const k in ids) ids[k] = `00000000-0000-0000-0000-00000000000${ids[k]}`
for (const [name, id] of Object.entries(ids))
  await db.query('insert into auth.users (id, email) values ($1, $2)', [id, `${name.toLowerCase()}@x.pe`])
await db.query(`update public.profiles set role = 'rescuer' where id = $1`, [ids.R])

let n = 0
const uuid = () => `10000000-0000-0000-0000-${String(++n).padStart(12, '0')}`
async function as(user, sql, params = []) {
  return db.transaction(async tx => {
    await tx.exec(`set local role authenticated`)
    await tx.query(`select set_config('request.jwt.claim.sub', $1, true)`, [ids[user]])
    return (await tx.query(sql, params)).rows
  })
}
const fails = async (user, sql, params, pattern) => {
  await assert.rejects(as(user, sql, params), pattern)
}
const E = uuid()
const pos = (user, extra = '') => as(user,
  `insert into gps_positions (id, expedition_id, user_id, latitude, longitude, accuracy_m, heading_deg, battery_percent, recorded_at, received_at)
   values ($1, $2, auth.uid(), -9.04, -77.6, 10, 90, 70, now(), '2000-01-01') ${extra} returning id, received_at`, [uuid(), E])
const visible = async (user, table) => (await as(user, `select user_id from ${table}`)).map(r => r.user_id).sort()

// Perfiles: rol protegido.
assert.equal((await as('A', 'select role, display_name from profiles where id = auth.uid()'))[0].role, 'hiker')
await fails('A', `update profiles set role = 'rescuer' where id = auth.uid()`, [], /permission denied/)
assert.equal((await as('A', `update profiles set display_name = 'Ana' where id = auth.uid() returning display_name`))[0].display_name, 'Ana')
assert.equal((await as('A', `update profiles set display_name = 'X' where id = $1 returning id`, [ids.B])).length, 0)

// Excursión: el dueño queda como integrante que comparte.
await as('A', `insert into expeditions (id, route_id) values ($1, 'laguna69')`, [E])
// Supabase (PostgREST) inserta con RETURNING: la fila nueva debe ser visible para quien se une.
await as('B', `insert into expedition_members (expedition_id, sharing_enabled) values ($1, true) on conflict do nothing returning *`, [E])
await as('C', `insert into expedition_members (expedition_id) values ($1) returning *`, [E])
assert.deepEqual((await as('A', 'select user_id, sharing_enabled from expedition_members order by user_id')).map(r => r.sharing_enabled), [true, true, false])
await fails('A', `update expeditions set owner_id = $1 where id = $2`, [ids.B, E], /permission denied/)

// Posiciones: la hora de recepción la pone el servidor; reenvíos sin duplicar.
const [first] = await pos('A')
assert.notEqual(first.received_at.getUTCFullYear(), 2000)
await pos('B'); await pos('C')
assert.equal((await as('A', `insert into gps_positions (id, expedition_id, latitude, longitude, recorded_at) values ($1, $2, -9, -77, now()) on conflict do nothing returning id`, [first.id, E])).length, 0)
await fails('A', `insert into gps_positions (id, expedition_id, user_id, latitude, longitude, recorded_at) values ($1, $2, $3, -9, -77, now())`, [uuid(), E, ids.B], /row-level security/)
await fails('D', `insert into gps_positions (id, expedition_id, latitude, longitude, recorded_at) values ($1, $2, -9, -77, now())`, [uuid(), E], /row-level security/)
await fails('A', `insert into gps_positions (id, expedition_id, latitude, longitude, recorded_at) values ($1, $2, 95, -77, now())`, [uuid(), E], /check constraint/)

assert.deepEqual(await visible('A', 'gps_positions'), [ids.A, ids.B])           // C no comparte
assert.deepEqual(await visible('C', 'gps_positions'), [ids.A, ids.B, ids.C])    // la propia siempre
assert.deepEqual(await visible('D', 'gps_positions'), [])
assert.deepEqual(await visible('D', 'expeditions').catch(() => []), [])
assert.deepEqual(await visible('R', 'gps_positions'), [])                       // sin SOS, nada
assert.equal((await as('R', 'select id from expeditions')).length, 0)

// SOS.
const S = uuid()
await fails('C', `insert into incidents (id, expedition_id, reason, status, recorded_at) values ($1, $2, 'x', 'acknowledged', now())`, [uuid(), E], /row-level security/)
await fails('D', `insert into incidents (id, expedition_id, reason, recorded_at) values ($1, $2, 'x', now())`, [uuid(), E], /row-level security/)
await as('C', `insert into incidents (id, expedition_id, latitude, longitude, accuracy_m, battery_percent, reason, recorded_at) values ($1, $2, -9.04, -77.6, 12, 40, 'Caída, tobillo', now())`, [S, E])
assert.equal((await as('A', 'select id from incidents')).length, 1)              // el grupo lo ve
assert.equal((await as('D', 'select id from incidents')).length, 0)
assert.equal((await as('R', 'select status from incidents'))[0].status, 'sent')
assert.equal((await as('R', 'select id from expeditions')).length, 1)
// Rescatista: posiciones de quien comparte y de quien pidió ayuda (C), no de otras excursiones.
assert.deepEqual(await visible('R', 'gps_positions'), [ids.A, ids.B, ids.C])

assert.equal((await as('C', `update incidents set status = 'closed' where id = $1 returning id`, [S])).length, 0)
await fails('R', `update incidents set reason = 'otro' where id = $1`, [S], /permission denied/)
const [ack] = await as('R', `update incidents set status = 'acknowledged', assigned_operator_id = auth.uid() where id = $1 returning acknowledged_at`, [S])
assert.ok(ack.acknowledged_at)

// B deja de compartir; A ya no ve sus posiciones.
await as('B', `update expedition_members set sharing_enabled = false where expedition_id = $1 and user_id = auth.uid()`, [E])
assert.deepEqual(await visible('A', 'gps_positions'), [ids.A])

// Al cerrar el SOS el rescatista deja de ver la excursión y sus posiciones.
const [closed] = await as('R', `update incidents set status = 'closed' where id = $1 returning closed_at`, [S])
assert.ok(closed.closed_at)
assert.deepEqual(await visible('R', 'gps_positions'), [])
assert.equal((await as('R', 'select id from incidents')).length, 1)              // el historial sigue visible

// Rutas: solo las propias.
await as('A', `insert into routes (name, geometry) values ('Mi ruta', '{"type":"LineString","coordinates":[[-77.6,-9],[-77.61,-9.01]]}')`)
assert.equal((await as('B', 'select id from routes')).length, 0)
await fails('A', `insert into routes (name, geometry) values ('Mal', '{"type":"Point","coordinates":[-77.6,-9]}')`, [], /check constraint/)

// Usuario anónimo (sin sesión): nada.
await assert.rejects(db.transaction(async tx => { await tx.exec('set local role anon'); await tx.query('insert into incidents (id, expedition_id, reason, recorded_at) values (gen_random_uuid(), $1, $2, now())', [E, 'x']) }), /row-level security|permission/)

// Plan de salida y excursión vencida (20261206000000_plan_salida_y_misiones.sql).
const V = uuid()
await as('D', `insert into expeditions (id, route_id, plan, expected_return_at) values ($1, 'churup', '{"ritmo":"normal"}', now() + interval '3 hours')`, [V])
const contact = async () => (await db.query('select last_contact_at from expeditions where id = $1', [V])).rows[0].last_contact_at
assert.ok(await contact())                                                          // lo pone el servidor
await fails('D', `update expeditions set last_contact_at = now() where id = $1`, [V], /permission denied/)
await as('D', `insert into gps_positions (id, expedition_id, latitude, longitude, battery_percent, recorded_at) values ($1, $2, -9.5, -77.44, 40, now())`, [uuid(), V])
assert.equal((await as('R', 'select id from expeditions where id = $1', [V])).length, 0)   // a tiempo: no la ve
// La vuelta prevista pasó hace más de 1 h: el rescatista ve la excursión y la posición de quien comparte.
await as('D', `update expeditions set expected_return_at = now() - interval '2 hours' where id = $1`, [V])
assert.equal((await as('R', 'select id from expeditions where id = $1', [V])).length, 1)
assert.equal((await as('R', 'select id from gps_positions where expedition_id = $1', [V])).length, 1)
assert.equal((await as('R', 'select user_id from expedition_members where expedition_id = $1', [V])).length, 1)
assert.equal((await as('A', 'select id from expeditions where id = $1', [V])).length, 0)   // otro senderista no
// Al terminar la excursión deja de estar vencida.
await as('D', `update expeditions set status = 'finished' where id = $1`, [V])
assert.equal((await as('R', 'select id from expeditions where id = $1', [V])).length, 0)
// Aviso adelantado por batería: vencida si no hubo contacto después de la hora avisada.
await as('D', `update expeditions set status = 'active', expected_return_at = now() + interval '3 hours', expected_contact_at = now() - interval '2 hours' where id = $1`, [V])
await db.query(`update expeditions set last_contact_at = now() - interval '3 hours' where id = $1`, [V])   // el teléfono calló antes
assert.equal((await as('R', 'select id from expeditions where id = $1', [V])).length, 1)
await as('D', `insert into gps_positions (id, expedition_id, latitude, longitude, recorded_at) values ($1, $2, -9.5, -77.44, now())`, [uuid(), V])
assert.equal((await as('R', 'select id from expeditions where id = $1', [V])).length, 0)   // volvió a dar señales

// Misiones: solo rescatistas; una por SOS; ligadas al SOS, la excursión y la ruta.
const M = uuid()
await fails('A', `insert into missions (id, title, type) values ($1, 'x', 'missing')`, [M], /row-level security/)
await as('R', `insert into missions (id, incident_id, expedition_id, route_id, title, type, status, latitude, longitude)
               values ($1, $2, $3, 'laguna69', 'SOS · Laguna 69', 'injured', 'active', -9.04, -77.6)`, [M, S, E])
assert.equal((await as('R', 'select incident_id from missions'))[0].incident_id, S)
assert.equal((await as('A', 'select id from missions')).length, 0)
await fails('R', `insert into missions (id, incident_id, title, type) values ($1, $2, 'otra', 'missing')`, [uuid(), S], /duplicate key|unique/)
await fails('R', `insert into missions (id, title, type, latitude) values ($1, 'x', 'missing', -9)`, [uuid()], /check constraint/)
assert.equal((await as('R', `update missions set status = 'closed', search_plan = '{"sectors":[]}' where id = $1 returning status`, [M]))[0].status, 'closed')

// Ruta real y rutas grabadas compartidas (20261208000000_ruta_real.sql).
const T = uuid(), U = uuid()
await as('A', `insert into expeditions (id, route_id) values ($1, 'churup')`, [T])
await as('B', `insert into expedition_members (expedition_id, sharing_enabled) values ($1, true) returning *`, [T])
// Cada integrante informa por dónde va en su propia fila; no en la de otro ni con un estado inventado.
const log = '[{"t":"2026-12-08T15:42:00Z","status":"on_other","route":"churup-mirador"}]'
await db.query(`update expeditions set last_contact_at = '2000-01-01' where id = $1`, [T])
assert.equal((await as('B', `update expedition_members set current_route_id = 'churup-mirador', route_status = 'on_other',
  route_status_since = now(), route_log = $2 where expedition_id = $1 and user_id = auth.uid() returning user_id`, [T, log])).length, 1)
assert.notEqual((await db.query('select last_contact_at from expeditions where id = $1', [T])).rows[0].last_contact_at.getUTCFullYear(), 2000)
assert.equal((await as('B', `update expedition_members set route_status = 'on_planned' where expedition_id = $1 and user_id = $2 returning user_id`, [T, ids.A])).length, 0)
await fails('B', `update expedition_members set route_status = 'perdido' where expedition_id = $1 and user_id = auth.uid()`, [T], /check constraint/)
await fails('B', `update expedition_members set route_log = '{}' where expedition_id = $1 and user_id = auth.uid()`, [T], /check constraint/)
await fails('B', `update expedition_members set joined_at = now() where expedition_id = $1 and user_id = auth.uid()`, [T], /permission denied/)
assert.equal((await as('A', `select route_status from expedition_members where expedition_id = $1 and user_id = $2`, [T, ids.B]))[0].route_status, 'on_other')
assert.equal((await as('R', `select user_id from expedition_members where expedition_id = $1`, [T])).length, 0)   // sin rescate, nada
// Una ruta grabada por A: la ve su grupo, el rescatista solo si la excursión necesita rescate, y nadie más.
await as('A', `insert into routes (id, name, geometry) values ($1, 'Grabada', '{"type":"LineString","coordinates":[[-77.6,-9],[-77.61,-9.01]]}')`, [U])
await as('A', `update expeditions set route_id = $2 where id = $1`, [T, U])
assert.equal((await as('B', 'select id from routes where id = $1', [U])).length, 1)
assert.equal((await as('D', 'select id from routes where id = $1', [U])).length, 0)
assert.equal((await as('R', 'select id from routes where id = $1', [U])).length, 0)
await as('B', `insert into incidents (id, expedition_id, reason, recorded_at) values ($1, $2, 'Me perdí', now())`, [uuid(), T])
assert.equal((await as('R', 'select id from routes where id = $1', [U])).length, 1)
assert.equal((await as('R', `select current_route_id from expedition_members where expedition_id = $1 and user_id = $2`, [T, ids.B]))[0].current_route_id, 'churup-mirador')
assert.equal((await as('B', `update routes set name = 'mía' where id = $1 returning id`, [U])).length, 0)   // verla no es editarla

// Ficha para el rescate y misiones centradas en una persona (20261208010000_personas_y_misiones.sql).
await as('D', `insert into emergency_info (phone, emergency_contact_name, emergency_contact_phone, blood_type, medical_notes, experience)
               values ('999 111 222', 'Rosa', '999 333 444', 'O+', 'Alergia a la penicilina', 'first')`)
assert.equal((await as('D', 'select blood_type from emergency_info'))[0].blood_type, 'O+')
await fails('D', `update emergency_info set blood_type = 'Z' where user_id = auth.uid()`, [], /check constraint/)
await fails('A', `insert into emergency_info (user_id, phone) values ($1, '1')`, [ids.B], /row-level security/)
assert.equal((await as('A', 'select user_id from emergency_info where user_id = $1', [ids.D])).length, 0)   // otro senderista no
assert.equal((await as('R', 'select user_id from emergency_info where user_id = $1', [ids.D])).length, 0)   // D no necesita rescate
await as('D', `update expeditions set expected_return_at = now() - interval '2 hours', expected_contact_at = null where id = $1`, [V])
assert.equal((await as('R', 'select medical_notes from emergency_info where user_id = $1', [ids.D]))[0].medical_notes, 'Alergia a la penicilina')
assert.equal((await as('R', `update emergency_info set phone = '0' where user_id = $1 returning user_id`, [ids.D])).length, 0)   // verla no es editarla
await as('D', `update expeditions set status = 'finished' where id = $1`, [V])
assert.equal((await as('R', 'select user_id from emergency_info where user_id = $1', [ids.D])).length, 0)   // terminó: ya no
// La misión queda a cargo de quien la crea, y solo un rescatista puede llevarla.
const P = uuid()
await as('R', `insert into missions (id, expedition_id, subject_user_id, route_id, title, type) values ($1, $2, $3, 'churup', 'D · Laguna Churup · a cargo de R', 'missing')`, [P, V, ids.D])
assert.equal((await as('R', 'select assigned_to from missions where id = $1', [P]))[0].assigned_to, ids.R)
await fails('R', `update missions set assigned_to = $2 where id = $1`, [P, ids.A], /a cargo de un rescatista/)

console.log('PASS: migración y políticas RLS')
