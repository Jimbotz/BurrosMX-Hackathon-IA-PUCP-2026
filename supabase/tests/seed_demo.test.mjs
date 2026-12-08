// Comprueba supabase/seed_demo.sql en PGlite: se aplica sobre todas las migraciones, se puede repetir y deja a la
// vista del rescatista justo lo que debe (SOS abiertos, excursiones vencidas y fichas solo de quien necesita rescate).
// Igual que rls.test.mjs, desde la carpeta donde instalaste PGlite:  node <repo>/supabase/tests/seed_demo.test.mjs
import { createRequire } from 'node:module'
import { readFileSync, readdirSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import assert from 'node:assert/strict'

const { PGlite } = await import(pathToFileURL(createRequire(`${process.cwd()}/`).resolve('@electric-sql/pglite')))
const dir = new URL('../migrations/', import.meta.url)
const db = new PGlite()
// auth.users con las columnas que llena el seed, como en Supabase.
await db.exec(`
  create role anon; create role authenticated;
  create schema auth;
  create table auth.users (instance_id uuid, id uuid primary key, aud text, role text, email text, encrypted_password text,
    email_confirmed_at timestamptz, raw_app_meta_data jsonb, raw_user_meta_data jsonb, created_at timestamptz, updated_at timestamptz,
    confirmation_token text, recovery_token text, email_change_token_new text, email_change text);
  create function auth.uid() returns uuid language sql stable as
    $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
  create publication supabase_realtime;
  grant usage on schema public, auth to anon, authenticated;
  alter default privileges in schema public grant all on tables to anon, authenticated;
`)
for (const f of readdirSync(dir).filter(f => f.endsWith('.sql')).sort()) await db.exec(readFileSync(new URL(f, dir), 'utf8'))
const seed = readFileSync(new URL('../seed_demo.sql', import.meta.url), 'utf8')
await db.exec(seed)
await db.exec(seed)  // repetirlo borra la demo anterior

const user = n => `0de30000-0000-4000-8000-${n.toString(16).padStart(12, '0')}`
const RESCUER = user(8)
async function as(id, sql) {
  return db.transaction(async tx => {
    await tx.exec('set local role authenticated')
    await tx.query(`select set_config('request.jwt.claim.sub', $1, true)`, [id])
    return (await tx.query(sql)).rows
  })
}

assert.equal((await db.query(`select count(*)::int n from public.profiles where display_name like '%'`)).rows[0].n, 8)
// Lo que ve AndesSAR.
const sos = await as(RESCUER, 'select reason, status from incidents order by recorded_at')
assert.deepEqual(sos.map(i => i.status).sort(), ['acknowledged', 'closed', 'sent'])
const rescue = (await as(RESCUER, 'select owner_id from expeditions')).map(e => e.owner_id).sort()
assert.deepEqual(rescue, [user(4), user(5), user(6), user(7)], 'solo las que necesitan rescate: 2 SOS abiertos y 2 vencidas')
const overdue = (await db.query('select owner_id from public.expeditions where public.is_overdue(id) order by owner_id')).rows.map(e => e.owner_id)
assert.deepEqual(overdue, [user(6), user(7)], 'Pedro no volvió; Lucía avisó por batería y no dio más señales')
const fichas = (await as(RESCUER, 'select user_id from emergency_info order by user_id')).map(f => f.user_id)
assert.deepEqual(fichas, [user(4), user(5), user(6), user(7)], 'la ficha de Ana no se ve: su excursión va bien')
const [carlos] = await as(RESCUER, `select route_status, current_route_id from expedition_members where user_id = '${user(5)}'`)
assert.deepEqual(carlos, { route_status: 'on_other', current_route_id: 'churup-mirador' })
const [mission] = await as(RESCUER, 'select title, subject_user_id, assigned_to from missions')
assert.deepEqual([mission.subject_user_id, mission.assigned_to], [user(5), RESCUER])
// Un senderista solo ve lo suyo y lo de su grupo.
assert.deepEqual((await as(user(3), 'select owner_id from expeditions order by started_at')).map(e => e.owner_id), [user(3), user(2)])
assert.equal((await as(user(1), 'select * from incidents')).length, 0)

console.log('PASS: datos de demostración')
