-- Una cuenta para toda la app (Senda y AndesSAR) y misiones centradas en una persona.
-- Se aplica después de 20261208000000_ruta_real.sql.
-- Las cuentas ya existían (profiles, con rol hiker o rescuer). El rol rescatista sigue asignándose solo desde el
-- panel de Supabase: si cualquiera pudiera elegirlo, vería las posiciones de quien pide ayuda.

-- 1. Ficha para el rescate --------------------------------------------------------------------------------
-- Datos que ayudan a buscar y atender a una persona. Todos son opcionales. Solo los ve su dueño y, mientras esa
-- persona esté en una excursión que necesita rescate (SOS abierto o vencida), los rescatistas.
create table public.emergency_info (
  user_id uuid primary key default auth.uid() references public.profiles on delete cascade,
  phone text check (length(phone) <= 30),
  emergency_contact_name text check (length(emergency_contact_name) <= 80),
  emergency_contact_phone text check (length(emergency_contact_phone) <= 30),
  blood_type text check (blood_type in ('O+', 'O-', 'A+', 'A-', 'B+', 'B-', 'AB+', 'AB-')),
  medical_notes text check (length(medical_notes) <= 300),          -- alergias, medicamentos, condiciones
  experience text check (experience in ('first', 'some', 'experienced')),
  updated_at timestamptz not null default now()
);

create function public.in_rescue(person uuid) returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (select 1 from public.expedition_members m where m.user_id = person and public.needs_rescue(m.expedition_id))
$$;

create function public.touch_updated_at() returns trigger
language plpgsql set search_path = '' as $$
begin
  new.updated_at := now();
  return new;
end $$;
create trigger touch_updated_at before update on public.emergency_info
  for each row execute function public.touch_updated_at();

alter table public.emergency_info enable row level security;
create policy "ver la ficha propia o, si es rescatista, la de quien necesita rescate" on public.emergency_info
  for select to authenticated using (user_id = auth.uid() or (public.is_rescuer() and public.in_rescue(user_id)));
create policy "crear la ficha propia" on public.emergency_info
  for insert to authenticated with check (user_id = auth.uid());
create policy "editar la ficha propia" on public.emergency_info
  for update to authenticated using (user_id = auth.uid()) with check (user_id = auth.uid());
create policy "borrar la ficha propia" on public.emergency_info
  for delete to authenticated using (user_id = auth.uid());

-- 2. Misiones: a quién se busca y quién la lleva ------------------------------------------------------------
-- subject_user_id: la persona buscada (quien envió el SOS o el dueño de la excursión vencida); null en un
-- reconocimiento. assigned_to: el rescatista a cargo; por defecto quien la crea.
alter table public.missions
  add column subject_user_id uuid references public.profiles on delete set null,
  add column assigned_to uuid default auth.uid() references public.profiles on delete set null;

create function public.mission_lead_is_rescuer() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  -- Solo valida a rescatistas: a un senderista ya lo rechaza RLS (las misiones son solo de rescatistas).
  if public.is_rescuer() and new.assigned_to is not null
     and not exists (select 1 from public.profiles where id = new.assigned_to and role = 'rescuer') then
    raise exception 'La misión solo puede quedar a cargo de un rescatista';
  end if;
  return new;
end $$;
create trigger mission_lead_is_rescuer before insert or update of assigned_to on public.missions
  for each row execute function public.mission_lead_is_rescuer();
