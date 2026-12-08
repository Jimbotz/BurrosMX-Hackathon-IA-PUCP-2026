-- Esquema del módulo GPS, navegación y SOS. Ver docs/GPS_BACKEND.md.
-- Convenciones: WGS84, metros, m/s, timestamptz en UTC. Los ids de excursiones, posiciones e
-- incidentes se generan en el dispositivo (UUID) para poder crearlos sin conexión y reenviarlos sin duplicar.

-- Perfiles ------------------------------------------------------------------

create table public.profiles (
  id uuid primary key references auth.users on delete cascade,
  display_name text check (length(display_name) <= 80),
  role text not null default 'hiker' check (role in ('hiker', 'rescuer')),
  created_at timestamptz not null default now()
);

-- Cada usuario nuevo recibe un perfil de senderista. El rol rescatista solo se asigna desde el
-- panel de Supabase o con la clave service_role (ver docs/GPS_BACKEND.md).
create function public.handle_new_user() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  insert into public.profiles (id, display_name)
  values (new.id, coalesce(new.raw_user_meta_data ->> 'display_name', split_part(new.email, '@', 1)));
  return new;
end $$;

create trigger on_auth_user_created after insert on auth.users
  for each row execute function public.handle_new_user();

-- Excursiones y rutas ---------------------------------------------------------

create table public.routes (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references public.profiles on delete cascade,
  name text not null check (length(name) between 1 and 120),
  -- GeoJSON LineString o MultiLineString, coordenadas [lon, lat].
  geometry jsonb not null check (geometry ->> 'type' in ('LineString', 'MultiLineString')),
  created_at timestamptz not null default now()
);

create table public.expeditions (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references public.profiles on delete cascade,
  -- id de rutas.json (p. ej. 'laguna69') o uuid de public.routes; null si no hay ruta planeada.
  route_id text,
  status text not null default 'active' check (status in ('active', 'paused', 'finished')),
  started_at timestamptz not null default now(),
  ended_at timestamptz
);

create table public.expedition_members (
  expedition_id uuid references public.expeditions on delete cascade,
  user_id uuid default auth.uid() references public.profiles on delete cascade,
  sharing_enabled boolean not null default false,
  joined_at timestamptz not null default now(),
  primary key (expedition_id, user_id)
);

-- Quien crea la excursión es su primer integrante y comparte su ubicación.
create function public.add_owner_as_member() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  insert into public.expedition_members (expedition_id, user_id, sharing_enabled)
  values (new.id, new.owner_id, true);
  return new;
end $$;

create trigger on_expedition_created after insert on public.expeditions
  for each row execute function public.add_owner_as_member();

-- Posiciones e incidentes ---------------------------------------------------------

create table public.gps_positions (
  id uuid primary key,
  expedition_id uuid not null references public.expeditions on delete cascade,
  user_id uuid not null default auth.uid() references public.profiles on delete cascade,
  latitude double precision not null check (latitude between -90 and 90),
  longitude double precision not null check (longitude between -180 and 180),
  altitude_m real,
  accuracy_m real check (accuracy_m >= 0),
  speed_mps real check (speed_mps >= 0),
  heading_deg real check (heading_deg >= 0 and heading_deg < 360),
  battery_percent smallint check (battery_percent between 0 and 100),
  recorded_at timestamptz not null,
  received_at timestamptz not null default now()
);
create index gps_positions_expedition_time on public.gps_positions (expedition_id, recorded_at);

create table public.incidents (
  id uuid primary key,
  expedition_id uuid not null references public.expeditions on delete cascade,
  user_id uuid not null default auth.uid() references public.profiles on delete cascade,
  -- Última ubicación conocida; null si el GPS aún no había obtenido ninguna.
  latitude double precision check (latitude between -90 and 90),
  longitude double precision check (longitude between -180 and 180),
  accuracy_m real check (accuracy_m >= 0),
  battery_percent smallint check (battery_percent between 0 and 100),
  reason text not null check (length(reason) between 1 and 500),
  -- 'pending' solo existe en el dispositivo: aquí el incidente ya fue recibido.
  status text not null default 'sent' check (status in ('sent', 'acknowledged', 'closed')),
  recorded_at timestamptz not null,
  received_at timestamptz not null default now(),
  assigned_operator_id uuid references public.profiles,
  acknowledged_at timestamptz,
  closed_at timestamptz
);
create index incidents_open on public.incidents (status, received_at) where status <> 'closed';

-- La hora de recepción la pone el servidor, no el dispositivo.
create function public.set_received_at() returns trigger
language plpgsql set search_path = '' as $$
begin
  new.received_at := now();
  return new;
end $$;

create trigger set_received_at before insert on public.gps_positions
  for each row execute function public.set_received_at();
create trigger set_received_at before insert on public.incidents
  for each row execute function public.set_received_at();

create function public.stamp_incident_status() returns trigger
language plpgsql set search_path = '' as $$
begin
  if new.status = 'acknowledged' and old.status = 'sent' then new.acknowledged_at := now(); end if;
  if new.status = 'closed' and old.status <> 'closed' then new.closed_at := now(); end if;
  return new;
end $$;

create trigger stamp_incident_status before update on public.incidents
  for each row execute function public.stamp_incident_status();

-- Funciones de permisos -------------------------------------------------------------
-- security definer: consultan tablas con RLS sin provocar recursión entre políticas.

create function public.is_rescuer() returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (select 1 from public.profiles where id = auth.uid() and role = 'rescuer')
$$;

create function public.is_member(expedition uuid) returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (select 1 from public.expedition_members where expedition_id = expedition and user_id = auth.uid())
$$;

create function public.is_owner(expedition uuid) returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (select 1 from public.expeditions where id = expedition and owner_id = auth.uid())
$$;

create function public.is_sharing(expedition uuid, member uuid) returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (select 1 from public.expedition_members
                 where expedition_id = expedition and user_id = member and sharing_enabled)
$$;

create function public.has_open_incident(expedition uuid) returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (select 1 from public.incidents where expedition_id = expedition and status <> 'closed')
$$;

create function public.shares_expedition_with(other uuid) returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (select 1 from public.expedition_members a
                 join public.expedition_members b using (expedition_id)
                 where a.user_id = auth.uid() and b.user_id = other)
$$;

-- Privilegios por columna: impiden cambiar el rol, la hora de recepción o la autoría -----------
-- (Supabase concede todo a anon y authenticated por defecto; RLS filtra las filas, esto las columnas).

revoke insert, update on public.profiles from anon, authenticated;
grant update (display_name) on public.profiles to authenticated;

revoke update on public.expedition_members from anon, authenticated;
grant update (sharing_enabled) on public.expedition_members to authenticated;

revoke update on public.gps_positions from anon, authenticated;

revoke update on public.incidents from anon, authenticated;
grant update (status, assigned_operator_id) on public.incidents to authenticated;

revoke update on public.expeditions from anon, authenticated;
grant update (route_id, status, ended_at) on public.expeditions to authenticated;

revoke update on public.routes from anon, authenticated;
grant update (name, geometry) on public.routes to authenticated;

-- Políticas RLS ------------------------------------------------------------------------

alter table public.profiles enable row level security;
alter table public.routes enable row level security;
alter table public.expeditions enable row level security;
alter table public.expedition_members enable row level security;
alter table public.gps_positions enable row level security;
alter table public.incidents enable row level security;

create policy "ver perfiles propios, del grupo o, si es rescatista, todos" on public.profiles
  for select to authenticated
  using (id = auth.uid() or public.shares_expedition_with(id) or public.is_rescuer());
create policy "editar el propio nombre" on public.profiles
  for update to authenticated using (id = auth.uid());

create policy "rutas propias" on public.routes
  for all to authenticated using (owner_id = auth.uid()) with check (owner_id = auth.uid());

create policy "ver excursiones propias, del grupo o con SOS abierto (rescatista)" on public.expeditions
  for select to authenticated
  using (owner_id = auth.uid() or public.is_member(id) or (public.is_rescuer() and public.has_open_incident(id)));
create policy "crear excursiones propias" on public.expeditions
  for insert to authenticated with check (owner_id = auth.uid());
create policy "actualizar excursiones propias" on public.expeditions
  for update to authenticated using (owner_id = auth.uid());
create policy "borrar excursiones propias" on public.expeditions
  for delete to authenticated using (owner_id = auth.uid());

-- Unirse requiere conocer el id de la excursión (se comparte como invitación).
create policy "ver integrantes del grupo" on public.expedition_members
  for select to authenticated
  using (public.is_member(expedition_id) or (public.is_rescuer() and public.has_open_incident(expedition_id)));
create policy "unirse a una excursión" on public.expedition_members
  for insert to authenticated with check (user_id = auth.uid());
create policy "elegir si se comparte la ubicación" on public.expedition_members
  for update to authenticated using (user_id = auth.uid());
create policy "salir o expulsar (dueño)" on public.expedition_members
  for delete to authenticated using (user_id = auth.uid() or public.is_owner(expedition_id));

create policy "registrar posiciones propias en excursiones donde participa" on public.gps_positions
  for insert to authenticated with check (user_id = auth.uid() and public.is_member(expedition_id));
create policy "ver posiciones propias, compartidas o de una emergencia" on public.gps_positions
  for select to authenticated
  using (
    user_id = auth.uid()
    or (public.is_member(expedition_id) and public.is_sharing(expedition_id, user_id))
    or (public.is_rescuer() and public.has_open_incident(expedition_id)
        and (public.is_sharing(expedition_id, user_id)
             or exists (select 1 from public.incidents i where i.expedition_id = gps_positions.expedition_id
                        and i.user_id = gps_positions.user_id and i.status <> 'closed')))
  );

create policy "crear SOS en excursiones donde participa" on public.incidents
  for insert to authenticated
  with check (user_id = auth.uid() and public.is_member(expedition_id)
              and status = 'sent' and assigned_operator_id is null);
create policy "ver SOS propios, del grupo o todos (rescatista)" on public.incidents
  for select to authenticated
  using (user_id = auth.uid() or public.is_member(expedition_id) or public.is_rescuer());
create policy "rescatistas atienden y cierran SOS" on public.incidents
  for update to authenticated using (public.is_rescuer()) with check (public.is_rescuer());

-- Tiempo real: el perfil SAR escucha incidentes y posiciones (Realtime respeta RLS).
alter publication supabase_realtime add table public.incidents, public.gps_positions;
