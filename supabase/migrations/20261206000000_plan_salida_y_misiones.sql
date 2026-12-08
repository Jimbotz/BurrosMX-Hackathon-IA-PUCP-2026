-- Senda ↔ AndesSAR: plan de salida, excursiones vencidas y misiones ligadas a los SOS.
-- Se aplica después de 20261202000000_gps_backend.sql y 20261202010000_member_sees_own_row.sql.

-- 1. Plan de salida y último contacto ---------------------------------------------------------------
-- plan: lo que Senda calcula en «Tu día» (ruta, variante, ritmo, tiempos). expected_return_at: vuelta prevista
-- al inicio del sendero. expected_contact_at: aviso adelantado (por ejemplo, la hora en que se agotará la batería).
-- last_contact_at: la pone el servidor cada vez que llega algo del teléfono (posición, SOS o cambio de plan).
alter table public.expeditions
  add column plan jsonb check (plan is null or jsonb_typeof(plan) = 'object'),
  add column expected_return_at timestamptz,
  add column expected_contact_at timestamptz,
  add column last_contact_at timestamptz;
grant update (plan, expected_return_at, expected_contact_at) on public.expeditions to authenticated;

create function public.stamp_contact_on_expedition() returns trigger
language plpgsql set search_path = '' as $$
begin
  new.last_contact_at := now();
  return new;
end $$;
create trigger stamp_contact before insert or update of plan, expected_return_at, expected_contact_at, status
  on public.expeditions for each row execute function public.stamp_contact_on_expedition();

-- security definer: un integrante que no es dueño también actualiza el último contacto de la excursión.
create function public.touch_last_contact() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  update public.expeditions
     set last_contact_at = greatest(coalesce(last_contact_at, new.received_at), new.received_at)
   where id = new.expedition_id;
  return new;
end $$;
create trigger touch_last_contact after insert on public.gps_positions
  for each row execute function public.touch_last_contact();
create trigger touch_last_contact after insert on public.incidents
  for each row execute function public.touch_last_contact();

-- 2. Excursión vencida -------------------------------------------------------------------------------
-- Sin tareas programadas: se evalúa al consultar. Vencida si sigue abierta y pasó 1 h de la vuelta prevista,
-- o 1 h del aviso adelantado sin que el teléfono haya vuelto a dar señales desde entonces.
-- ponytail: margen fijo de 1 h (igual que RETURN_GRACE_MIN en tracking/vuelta.mjs); por ruta si hace falta.
create function public.is_overdue(expedition uuid) returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (
    select 1 from public.expeditions e
     where e.id = expedition and e.status <> 'finished'
       and (e.expected_return_at + interval '1 hour' < now()
            or (e.expected_contact_at + interval '1 hour' < now()
                and (e.last_contact_at is null or e.last_contact_at < e.expected_contact_at))))
$$;

create function public.needs_rescue(expedition uuid) returns boolean
language sql stable security definer set search_path = '' as $$
  select public.has_open_incident(expedition) or public.is_overdue(expedition)
$$;

-- El rescatista ve la excursión, su grupo y sus posiciones si hay un SOS abierto o si está vencida.
drop policy "ver excursiones propias, del grupo o con SOS abierto (rescatista)" on public.expeditions;
create policy "ver excursiones propias, del grupo o que necesitan rescate (rescatista)" on public.expeditions
  for select to authenticated
  using (owner_id = auth.uid() or public.is_member(id) or (public.is_rescuer() and public.needs_rescue(id)));

drop policy "ver integrantes del grupo" on public.expedition_members;
create policy "ver integrantes del grupo" on public.expedition_members
  for select to authenticated
  using (user_id = auth.uid() or public.is_member(expedition_id)
         or (public.is_rescuer() and public.needs_rescue(expedition_id)));

drop policy "ver posiciones propias, compartidas o de una emergencia" on public.gps_positions;
create policy "ver posiciones propias, compartidas o de una emergencia" on public.gps_positions
  for select to authenticated
  using (
    user_id = auth.uid()
    or (public.is_member(expedition_id) and public.is_sharing(expedition_id, user_id))
    or (public.is_rescuer() and public.needs_rescue(expedition_id)
        and (public.is_sharing(expedition_id, user_id)
             or exists (select 1 from public.incidents i where i.expedition_id = gps_positions.expedition_id
                        and i.user_id = gps_positions.user_id and i.status <> 'closed')))
  );

-- 3. Misiones de AndesSAR ------------------------------------------------------------------------------
-- Antes vivían solo en el dispositivo; aquí se comparten entre rescatistas y quedan ligadas al SOS,
-- a la excursión y a la ruta de Senda. Un SOS tiene como máximo una misión.
create table public.missions (
  id uuid primary key default gen_random_uuid(),
  created_by uuid not null default auth.uid() references public.profiles,
  incident_id uuid references public.incidents on delete set null,
  expedition_id uuid references public.expeditions on delete set null,
  route_id text check (length(route_id) <= 60),
  title text not null check (length(title) between 1 and 100),
  type text not null check (type in ('missing', 'injured', 'reconnaissance', 'other')),
  status text not null default 'planned' check (status in ('planned', 'active', 'closed')),
  description text not null default '' check (length(description) <= 500),
  latitude double precision check (latitude between -90 and 90),
  longitude double precision check (longitude between -180 and 180),
  search_plan jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  check ((latitude is null) = (longitude is null))
);
create unique index missions_one_per_incident on public.missions (incident_id) where incident_id is not null;
alter table public.missions enable row level security;

create policy "rescatistas gestionan misiones" on public.missions
  for all to authenticated using (public.is_rescuer()) with check (public.is_rescuer());

alter publication supabase_realtime add table public.missions;
