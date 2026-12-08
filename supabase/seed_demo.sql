-- Datos de demostración para ver AndesSAR con excursiones reales en curso. TODO ES FICTICIO.
-- Personas inventadas con correos @demo.andesguard.invalid y sin contraseña: no pueden iniciar sesión.
-- Requiere todas las migraciones de supabase/migrations/ (hasta 20261208010000_personas_y_misiones.sql).
-- Uso: pegar en el editor SQL de Supabase y ejecutar. Se puede repetir: borra la demo anterior y la vuelve a crear
-- con horas relativas a ahora. Para ver la sección de rescate, tu cuenta debe ser rescatista (docs/GPS_BACKEND.md).
-- Para quitarla: ejecuta solo el bloque «1. Borrar la demo anterior».
-- Generado por un script a partir de app/senderismo_web/rutas.json (posiciones sobre los senderos reales).
begin;

-- 1. Borrar la demo anterior (las misiones primero: created_by no se borra en cascada).
delete from public.missions where created_by in (select id from auth.users where email like '%@demo.andesguard.invalid')
   or subject_user_id in (select id from auth.users where email like '%@demo.andesguard.invalid');
delete from auth.users where email like '%@demo.andesguard.invalid';

-- 2. Personas (el trigger on_auth_user_created crea su perfil de senderista).
insert into auth.users (instance_id, id, aud, role, email, encrypted_password, email_confirmed_at, raw_app_meta_data,
  raw_user_meta_data, created_at, updated_at, confirmation_token, recovery_token, email_change_token_new, email_change) values
  ('00000000-0000-0000-0000-000000000000', '0de30000-0000-4000-8000-000000000001', 'authenticated', 'authenticated', 'demo1@demo.andesguard.invalid', '', now(), '{"provider":"email","providers":["email"]}', '{"display_name": "Ana Quispe"}', now(), now(), '', '', '', ''),
  ('00000000-0000-0000-0000-000000000000', '0de30000-0000-4000-8000-000000000002', 'authenticated', 'authenticated', 'demo2@demo.andesguard.invalid', '', now(), '{"provider":"email","providers":["email"]}', '{"display_name": "Diego Torres"}', now(), now(), '', '', '', ''),
  ('00000000-0000-0000-0000-000000000000', '0de30000-0000-4000-8000-000000000003', 'authenticated', 'authenticated', 'demo3@demo.andesguard.invalid', '', now(), '{"provider":"email","providers":["email"]}', '{"display_name": "Valeria Ríos"}', now(), now(), '', '', '', ''),
  ('00000000-0000-0000-0000-000000000000', '0de30000-0000-4000-8000-000000000004', 'authenticated', 'authenticated', 'demo4@demo.andesguard.invalid', '', now(), '{"provider":"email","providers":["email"]}', '{"display_name": "Rosa Huamán"}', now(), now(), '', '', '', ''),
  ('00000000-0000-0000-0000-000000000000', '0de30000-0000-4000-8000-000000000005', 'authenticated', 'authenticated', 'demo5@demo.andesguard.invalid', '', now(), '{"provider":"email","providers":["email"]}', '{"display_name": "Carlos Mendoza"}', now(), now(), '', '', '', ''),
  ('00000000-0000-0000-0000-000000000000', '0de30000-0000-4000-8000-000000000006', 'authenticated', 'authenticated', 'demo6@demo.andesguard.invalid', '', now(), '{"provider":"email","providers":["email"]}', '{"display_name": "Pedro Salazar"}', now(), now(), '', '', '', ''),
  ('00000000-0000-0000-0000-000000000000', '0de30000-0000-4000-8000-000000000007', 'authenticated', 'authenticated', 'demo7@demo.andesguard.invalid', '', now(), '{"provider":"email","providers":["email"]}', '{"display_name": "Lucía Paredes"}', now(), now(), '', '', '', ''),
  ('00000000-0000-0000-0000-000000000000', '0de30000-0000-4000-8000-000000000008', 'authenticated', 'authenticated', 'demo8@demo.andesguard.invalid', '', now(), '{"provider":"email","providers":["email"]}', '{"display_name": "Brigada Huaraz (demo)"}', now(), now(), '', '', '', '');
update public.profiles set role = 'rescuer' where id = '0de30000-0000-4000-8000-000000000008';

-- 3. Fichas para el rescate (los rescatistas solo las ven mientras la persona necesita rescate).
insert into public.emergency_info (user_id, phone, emergency_contact_name, emergency_contact_phone, blood_type, medical_notes, experience) values
  ('0de30000-0000-4000-8000-000000000004', '987 654 321', 'Marta Huamán (madre)', '943 111 222', 'O+', 'Asma leve: lleva inhalador. Alergia a la penicilina.', 'some'),
  ('0de30000-0000-4000-8000-000000000005', '956 222 333', 'Julia Mendoza', '956 444 555', 'A+', null, 'first'),
  ('0de30000-0000-4000-8000-000000000006', '934 777 888', 'Óscar Salazar (hermano)', '934 999 000', 'B-', 'Diabetes tipo 1: insulina en la mochila.', 'experienced'),
  ('0de30000-0000-4000-8000-000000000007', '965 123 456', 'Carmen Paredes', '965 654 321', 'O-', null, 'some'),
  ('0de30000-0000-4000-8000-000000000001', '912 345 678', 'Luis Quispe', '912 876 543', 'AB+', null, 'experienced');

-- 4. Excursiones con su plan de salida. expected_return_at = inicio + duración prevista.
insert into public.expeditions (id, owner_id, route_id, status, started_at, ended_at, plan, expected_return_at, expected_contact_at) values
  ('0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', 'laguna69', 'active', now() - interval '150 minutes', null, '{"ruta": "laguna69", "nombre": "Laguna 69", "variante": null, "ritmo": "normal", "opcion": null, "traslado_min": 0, "subida_min": 182, "bajada_min": 99, "total_min": 330}'::jsonb || jsonb_build_object('inicio', now() - interval '150 minutes'), now() + interval '180 minutes', null),
  ('0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', 'churup', 'active', now() - interval '95 minutes', null, '{"ruta": "churup", "nombre": "Laguna Churup", "variante": "Sendero directo", "ritmo": "normal", "opcion": null, "traslado_min": 0, "subida_min": 132, "bajada_min": 72, "total_min": 240}'::jsonb || jsonb_build_object('inicio', now() - interval '95 minutes'), now() + interval '145 minutes', null),
  ('0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', 'laguna69', 'active', now() - interval '240 minutes', null, '{"ruta": "laguna69", "nombre": "Laguna 69", "variante": null, "ritmo": "normal", "opcion": null, "traslado_min": 0, "subida_min": 165, "bajada_min": 90, "total_min": 300}'::jsonb || jsonb_build_object('inicio', now() - interval '240 minutes'), now() + interval '60 minutes', null),
  ('0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', 'churup', 'active', now() - interval '180 minutes', null, '{"ruta": "churup", "nombre": "Laguna Churup", "variante": "Sendero directo", "ritmo": "normal", "opcion": null, "traslado_min": 0, "subida_min": 132, "bajada_min": 72, "total_min": 240}'::jsonb || jsonb_build_object('inicio', now() - interval '180 minutes'), now() + interval '60 minutes', null),
  ('0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', 'pastoruri', 'active', now() - interval '420 minutes', null, '{"ruta": "pastoruri", "nombre": "Mirador Pastoruri", "variante": null, "ritmo": "normal", "opcion": null, "traslado_min": 0, "subida_min": 132, "bajada_min": 72, "total_min": 240}'::jsonb || jsonb_build_object('inicio', now() - interval '420 minutes'), now() - interval '180 minutes', null),
  ('0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', 'wilcacocha', 'active', now() - interval '200 minutes', null, '{"ruta": "wilcacocha", "nombre": "Laguna Wilcacocha", "variante": "Por el sendero rural", "ritmo": "normal", "opcion": null, "traslado_min": 0, "subida_min": 182, "bajada_min": 99, "total_min": 330}'::jsonb || jsonb_build_object('inicio', now() - interval '200 minutes') || jsonb_build_object('aviso', jsonb_build_object('tipo', 'bateria', 'hora', now() - interval '130 minutes', 'porcentaje', 9, 'latitude', -9.601552, 'longitude', -77.521912)), now() + interval '130 minutes', now() - interval '130 minutes'),
  ('0de30000-0000-4000-8000-000000000107', '0de30000-0000-4000-8000-000000000003', 'paron', 'finished', now() - interval '300 minutes', now() - interval '190 minutes', '{"ruta": "paron", "nombre": "Mirador de Parón", "variante": null, "ritmo": "normal", "opcion": null, "traslado_min": 0, "subida_min": 66, "bajada_min": 36, "total_min": 120}'::jsonb || jsonb_build_object('inicio', now() - interval '300 minutes'), now() - interval '180 minutes', null);
-- Valeria va con Diego (el dueño entra solo como integrante por el trigger on_expedition_created).
insert into public.expedition_members (expedition_id, user_id, sharing_enabled) values ('0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', true);

-- 5. Posiciones sobre los senderos (recorded_at es la hora del teléfono; received_at la pone el servidor).
insert into public.gps_positions (id, expedition_id, user_id, latitude, longitude, accuracy_m, battery_percent, recorded_at) values
  ('0de30000-0000-4000-8000-000000001000', '0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', -9.046841, -77.60952, 9, 92, now() - interval '150 minutes'),
  ('0de30000-0000-4000-8000-000000001001', '0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', -9.04574, -77.608477, 9, 90, now() - interval '134 minutes'),
  ('0de30000-0000-4000-8000-000000001002', '0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', -9.039077, -77.606657, 9, 87, now() - interval '117 minutes'),
  ('0de30000-0000-4000-8000-000000001003', '0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', -9.032829, -77.606351, 9, 85, now() - interval '101 minutes'),
  ('0de30000-0000-4000-8000-000000001004', '0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', -9.029321, -77.603379, 9, 83, now() - interval '84 minutes'),
  ('0de30000-0000-4000-8000-000000001005', '0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', -9.026154, -77.600407, 9, 80, now() - interval '68 minutes'),
  ('0de30000-0000-4000-8000-000000001006', '0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', -9.025852, -77.598958, 9, 78, now() - interval '51 minutes'),
  ('0de30000-0000-4000-8000-000000001007', '0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', -9.026219, -77.598536, 9, 76, now() - interval '35 minutes'),
  ('0de30000-0000-4000-8000-000000001008', '0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', -9.023442, -77.598422, 9, 73, now() - interval '18 minutes'),
  ('0de30000-0000-4000-8000-000000001009', '0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000001', -9.020493, -77.599446, 9, 71, now() - interval '2 minutes'),
  ('0de30000-0000-4000-8000-00000000100a', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', -9.505656, -77.442322, 9, 88, now() - interval '95 minutes'),
  ('0de30000-0000-4000-8000-00000000100b', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', -9.504559, -77.441988, 9, 87, now() - interval '85 minutes'),
  ('0de30000-0000-4000-8000-00000000100c', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', -9.503137, -77.441563, 9, 86, now() - interval '74 minutes'),
  ('0de30000-0000-4000-8000-00000000100d', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', -9.502011, -77.440856, 9, 84, now() - interval '64 minutes'),
  ('0de30000-0000-4000-8000-00000000100e', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', -9.501145, -77.440726, 9, 83, now() - interval '53 minutes'),
  ('0de30000-0000-4000-8000-00000000100f', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', -9.499809, -77.440494, 9, 82, now() - interval '43 minutes'),
  ('0de30000-0000-4000-8000-000000001010', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', -9.498083, -77.440564, 9, 81, now() - interval '32 minutes'),
  ('0de30000-0000-4000-8000-000000001011', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', -9.497414, -77.440569, 9, 79, now() - interval '22 minutes'),
  ('0de30000-0000-4000-8000-000000001012', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', -9.495862, -77.440514, 9, 78, now() - interval '11 minutes'),
  ('0de30000-0000-4000-8000-000000001013', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000002', -9.494056, -77.439849, 9, 77, now() - interval '1 minutes'),
  ('0de30000-0000-4000-8000-000000001014', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.505656, -77.442322, 9, 64, now() - interval '95 minutes'),
  ('0de30000-0000-4000-8000-000000001015', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.504559, -77.441988, 9, 63, now() - interval '85 minutes'),
  ('0de30000-0000-4000-8000-000000001016', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.503247, -77.441628, 9, 61, now() - interval '75 minutes'),
  ('0de30000-0000-4000-8000-000000001017', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.502323, -77.440927, 9, 60, now() - interval '64 minutes'),
  ('0de30000-0000-4000-8000-000000001018', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.501414, -77.44077, 9, 59, now() - interval '54 minutes'),
  ('0de30000-0000-4000-8000-000000001019', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.500187, -77.440595, 9, 57, now() - interval '44 minutes'),
  ('0de30000-0000-4000-8000-00000000101a', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.498513, -77.440547, 9, 56, now() - interval '34 minutes'),
  ('0de30000-0000-4000-8000-00000000101b', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.49756, -77.440611, 9, 55, now() - interval '23 minutes'),
  ('0de30000-0000-4000-8000-00000000101c', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.496321, -77.440517, 9, 53, now() - interval '13 minutes'),
  ('0de30000-0000-4000-8000-00000000101d', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.494879, -77.440299, 9, 52, now() - interval '3 minutes'),
  ('0de30000-0000-4000-8000-00000000101e', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.046841, -77.60952, 9, 70, now() - interval '240 minutes'),
  ('0de30000-0000-4000-8000-00000000101f', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.0416, -77.607523, 9, 66, now() - interval '215 minutes'),
  ('0de30000-0000-4000-8000-000000001020', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.032341, -77.606184, 9, 61, now() - interval '190 minutes'),
  ('0de30000-0000-4000-8000-000000001021', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.026578, -77.601848, 9, 57, now() - interval '165 minutes'),
  ('0de30000-0000-4000-8000-000000001022', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.025694, -77.598909, 9, 53, now() - interval '140 minutes'),
  ('0de30000-0000-4000-8000-000000001023', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.024308, -77.598228, 9, 48, now() - interval '116 minutes'),
  ('0de30000-0000-4000-8000-000000001024', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.019887, -77.599914, 9, 44, now() - interval '91 minutes'),
  ('0de30000-0000-4000-8000-000000001025', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.017904, -77.601928, 9, 40, now() - interval '66 minutes'),
  ('0de30000-0000-4000-8000-000000001026', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.013623, -77.603261, 9, 35, now() - interval '41 minutes'),
  ('0de30000-0000-4000-8000-000000001027', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.013473, -77.60633, 9, 31, now() - interval '16 minutes'),
  ('0de30000-0000-4000-8000-000000001028', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.505656, -77.442322, 9, 81, now() - interval '180 minutes'),
  ('0de30000-0000-4000-8000-000000001029', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.504559, -77.441988, 9, 77, now() - interval '164 minutes'),
  ('0de30000-0000-4000-8000-00000000102a', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.502953, -77.441296, 9, 73, now() - interval '148 minutes'),
  ('0de30000-0000-4000-8000-00000000102b', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.501929, -77.440793, 9, 68, now() - interval '132 minutes'),
  ('0de30000-0000-4000-8000-00000000102c', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.500187, -77.440595, 9, 64, now() - interval '116 minutes'),
  ('0de30000-0000-4000-8000-00000000102d', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.498513, -77.440547, 9, 60, now() - interval '100 minutes'),
  ('0de30000-0000-4000-8000-00000000102e', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.505656, -77.442322, 9, 58, now() - interval '95 minutes'),
  ('0de30000-0000-4000-8000-00000000102f', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.501929, -77.440793, 9, 56, now() - interval '86 minutes'),
  ('0de30000-0000-4000-8000-000000001030', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.497954, -77.44053, 9, 53, now() - interval '77 minutes'),
  ('0de30000-0000-4000-8000-000000001031', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.493125, -77.43911, 9, 51, now() - interval '68 minutes'),
  ('0de30000-0000-4000-8000-000000001032', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.490846, -77.436572, 9, 49, now() - interval '60 minutes'),
  ('0de30000-0000-4000-8000-000000001033', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.487964, -77.43523, 9, 46, now() - interval '51 minutes'),
  ('0de30000-0000-4000-8000-000000001034', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.485538, -77.434471, 9, 44, now() - interval '42 minutes'),
  ('0de30000-0000-4000-8000-000000001035', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', -9.899572, -77.185275, 9, 77, now() - interval '420 minutes'),
  ('0de30000-0000-4000-8000-000000001036', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', -9.900908, -77.184767, 9, 73, now() - interval '397 minutes'),
  ('0de30000-0000-4000-8000-000000001037', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', -9.902495, -77.184443, 9, 69, now() - interval '374 minutes'),
  ('0de30000-0000-4000-8000-000000001038', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', -9.903454, -77.184703, 9, 65, now() - interval '352 minutes'),
  ('0de30000-0000-4000-8000-000000001039', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', -9.905454, -77.184408, 9, 61, now() - interval '329 minutes'),
  ('0de30000-0000-4000-8000-00000000103a', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', -9.90654, -77.184271, 9, 56, now() - interval '306 minutes'),
  ('0de30000-0000-4000-8000-00000000103b', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', -9.908102, -77.184317, 9, 52, now() - interval '283 minutes'),
  ('0de30000-0000-4000-8000-00000000103c', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', -9.908983, -77.184333, 9, 48, now() - interval '261 minutes'),
  ('0de30000-0000-4000-8000-00000000103d', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', -9.909968, -77.184563, 9, 44, now() - interval '238 minutes'),
  ('0de30000-0000-4000-8000-00000000103e', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000006', -9.911563, -77.184639, 9, 40, now() - interval '215 minutes'),
  ('0de30000-0000-4000-8000-00000000103f', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', -9.596771, -77.513218, 9, 38, now() - interval '200 minutes'),
  ('0de30000-0000-4000-8000-000000001040', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', -9.596149, -77.514237, 9, 35, now() - interval '193 minutes'),
  ('0de30000-0000-4000-8000-000000001041', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', -9.59672, -77.514464, 9, 32, now() - interval '187 minutes'),
  ('0de30000-0000-4000-8000-000000001042', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', -9.597248, -77.515019, 9, 28, now() - interval '180 minutes'),
  ('0de30000-0000-4000-8000-000000001043', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', -9.597808, -77.515688, 9, 25, now() - interval '173 minutes'),
  ('0de30000-0000-4000-8000-000000001044', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', -9.598416, -77.516584, 9, 22, now() - interval '167 minutes'),
  ('0de30000-0000-4000-8000-000000001045', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', -9.598981, -77.517327, 9, 19, now() - interval '160 minutes'),
  ('0de30000-0000-4000-8000-000000001046', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', -9.600653, -77.51828, 9, 15, now() - interval '153 minutes'),
  ('0de30000-0000-4000-8000-000000001047', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', -9.600876, -77.52072, 9, 12, now() - interval '147 minutes'),
  ('0de30000-0000-4000-8000-000000001048', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000007', -9.601552, -77.521912, 9, 9, now() - interval '140 minutes'),
  ('0de30000-0000-4000-8000-000000001049', '0de30000-0000-4000-8000-000000000107', '0de30000-0000-4000-8000-000000000003', -9.000326, -77.684905, 9, 95, now() - interval '300 minutes'),
  ('0de30000-0000-4000-8000-00000000104a', '0de30000-0000-4000-8000-000000000107', '0de30000-0000-4000-8000-000000000003', -9.001088, -77.684607, 9, 92, now() - interval '278 minutes'),
  ('0de30000-0000-4000-8000-00000000104b', '0de30000-0000-4000-8000-000000000107', '0de30000-0000-4000-8000-000000000003', -9.001842, -77.684431, 9, 89, now() - interval '256 minutes'),
  ('0de30000-0000-4000-8000-00000000104c', '0de30000-0000-4000-8000-000000000107', '0de30000-0000-4000-8000-000000000003', -9.001597, -77.683786, 9, 86, now() - interval '234 minutes'),
  ('0de30000-0000-4000-8000-00000000104d', '0de30000-0000-4000-8000-000000000107', '0de30000-0000-4000-8000-000000000003', -9.000552, -77.682024, 9, 83, now() - interval '212 minutes'),
  ('0de30000-0000-4000-8000-00000000104e', '0de30000-0000-4000-8000-000000000107', '0de30000-0000-4000-8000-000000000003', -9.000305, -77.681432, 9, 80, now() - interval '190 minutes');

-- 6. Por dónde va cada integrante (tracking/ruta-real.mjs lo informa desde el teléfono).
update public.expedition_members set current_route_id = 'laguna69', route_status = 'on_planned', route_status_since = now() - interval '120 minutes', route_log = jsonb_build_array(jsonb_build_object('t', now() - interval '120 minutes', 'status', 'on_planned', 'route', 'laguna69'))
  where expedition_id = '0de30000-0000-4000-8000-000000000101' and user_id = '0de30000-0000-4000-8000-000000000001';
update public.expedition_members set current_route_id = 'churup', route_status = 'on_planned', route_status_since = now() - interval '80 minutes', route_log = jsonb_build_array(jsonb_build_object('t', now() - interval '80 minutes', 'status', 'on_planned', 'route', 'churup'))
  where expedition_id = '0de30000-0000-4000-8000-000000000102' and user_id = '0de30000-0000-4000-8000-000000000002';
update public.expedition_members set current_route_id = 'churup', route_status = 'on_planned', route_status_since = now() - interval '78 minutes', route_log = jsonb_build_array(jsonb_build_object('t', now() - interval '78 minutes', 'status', 'on_planned', 'route', 'churup'))
  where expedition_id = '0de30000-0000-4000-8000-000000000102' and user_id = '0de30000-0000-4000-8000-000000000003';
update public.expedition_members set current_route_id = 'laguna69', route_status = 'on_planned', route_status_since = now() - interval '215 minutes', route_log = jsonb_build_array(jsonb_build_object('t', now() - interval '215 minutes', 'status', 'on_planned', 'route', 'laguna69'))
  where expedition_id = '0de30000-0000-4000-8000-000000000103' and user_id = '0de30000-0000-4000-8000-000000000004';
update public.expedition_members set current_route_id = 'churup-mirador', route_status = 'on_other', route_status_since = now() - interval '88 minutes', route_log = jsonb_build_array(jsonb_build_object('t', now() - interval '160 minutes', 'status', 'on_planned', 'route', 'churup'), jsonb_build_object('t', now() - interval '88 minutes', 'status', 'on_other', 'route', 'churup-mirador'))
  where expedition_id = '0de30000-0000-4000-8000-000000000104' and user_id = '0de30000-0000-4000-8000-000000000005';
update public.expedition_members set current_route_id = 'pastoruri', route_status = 'on_planned', route_status_since = now() - interval '395 minutes', route_log = jsonb_build_array(jsonb_build_object('t', now() - interval '395 minutes', 'status', 'on_planned', 'route', 'pastoruri'))
  where expedition_id = '0de30000-0000-4000-8000-000000000105' and user_id = '0de30000-0000-4000-8000-000000000006';
update public.expedition_members set current_route_id = 'wilcacocha', route_status = 'on_planned', route_status_since = now() - interval '180 minutes', route_log = jsonb_build_array(jsonb_build_object('t', now() - interval '180 minutes', 'status', 'on_planned', 'route', 'wilcacocha'))
  where expedition_id = '0de30000-0000-4000-8000-000000000106' and user_id = '0de30000-0000-4000-8000-000000000007';

-- 7. SOS: uno sin atender, uno atendido y uno ya cerrado.
insert into public.incidents (id, expedition_id, user_id, latitude, longitude, accuracy_m, battery_percent, reason, status, recorded_at,
  assigned_operator_id, acknowledged_at, closed_at) values
  ('0de30000-0000-4000-8000-000000000201', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000004', -9.013473, -77.60633, 8, 31, 'Lesión', 'sent', now() - interval '14 minutes', null, null, null),
  ('0de30000-0000-4000-8000-000000000202', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000005', -9.485538, -77.434471, 22, 44, 'Me perdí', 'acknowledged', now() - interval '45 minutes', '0de30000-0000-4000-8000-000000000008', now() - interval '38 minutes', null),
  ('0de30000-0000-4000-8000-000000000203', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000003', -9.494879, -77.440299, 12, 58, 'Mal tiempo', 'closed', now() - interval '70 minutes', '0de30000-0000-4000-8000-000000000008', now() - interval '66 minutes', now() - interval '50 minutes');

-- 8. Misión del SOS atendido: centrada en Carlos y a cargo de la brigada (nombre por defecto de la app).
insert into public.missions (id, created_by, incident_id, expedition_id, route_id, title, type, status, description, latitude, longitude,
  subject_user_id, assigned_to) values
  ('0de30000-0000-4000-8000-000000000301', '0de30000-0000-4000-8000-000000000008', '0de30000-0000-4000-8000-000000000202', '0de30000-0000-4000-8000-000000000104', 'churup-mirador', 'Carlos Mendoza · Laguna Churup · a cargo de Brigada Huaraz (demo)',
   'missing', 'active', 'Motivo: Me perdí. Había elegido el sendero directo y tomó el del mirador. Neblina en la zona.', -9.485538, -77.434471,
   '0de30000-0000-4000-8000-000000000005', '0de30000-0000-4000-8000-000000000008');

-- 9. Último contacto real: los triggers lo ponen en now() al insertar, así que se corrige al final.
update public.expeditions e set last_contact_at = (select max(recorded_at) from public.gps_positions p where p.expedition_id = e.id)
 where e.id in ('0de30000-0000-4000-8000-000000000101', '0de30000-0000-4000-8000-000000000102', '0de30000-0000-4000-8000-000000000103', '0de30000-0000-4000-8000-000000000104', '0de30000-0000-4000-8000-000000000105', '0de30000-0000-4000-8000-000000000106', '0de30000-0000-4000-8000-000000000107');
-- Lucía avisó que su batería se agotaba (aviso en su plan) y desde entonces no hay señales.
update public.expeditions set last_contact_at = now() - interval '140 minutes' where id = '0de30000-0000-4000-8000-000000000106';

commit;
