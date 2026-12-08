-- Ruta real de cada integrante y rutas grabadas visibles para el grupo y para AndesSAR.
-- Se aplica después de 20261206000000_plan_salida_y_misiones.sql.

-- 1. Por dónde va de verdad --------------------------------------------------------------------------
-- expeditions.route_id es la ruta que se eligió al empezar. Cada integrante es libre de tomar otra, así que el
-- teléfono (tracking/ruta-real.mjs) informa en su propia fila por cuál va. Así AndesSAR busca en el sendero real.
-- current_route_id: sendero por el que va o, si salió de todos, el último que pisó (id de rutas.json o uuid de routes).
-- route_status: approach (camino al inicio), on_planned, on_other (otra variante u otro destino), off_trail.
-- route_log: los últimos cambios [{ t, status, route }], para ver cuándo cambió de sendero. Sin coordenadas: las
-- posiciones siguen en gps_positions con sus propias reglas. El teléfono solo informa si comparte su ubicación.
alter table public.expedition_members
  add column current_route_id text check (length(current_route_id) <= 60),
  add column route_status text check (route_status in ('approach', 'on_planned', 'on_other', 'off_trail')),
  add column route_status_since timestamptz,
  add column route_log jsonb check (route_log is null or jsonb_typeof(route_log) = 'array');
grant update (current_route_id, route_status, route_status_since, route_log) on public.expedition_members to authenticated;

-- Un cambio de ruta también es contacto con el teléfono. security definer: el integrante no es dueño de la excursión.
create function public.touch_last_contact_now() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  update public.expeditions set last_contact_at = now() where id = new.expedition_id;
  return new;
end $$;
create trigger touch_last_contact after update of current_route_id, route_status, route_log on public.expedition_members
  for each row execute function public.touch_last_contact_now();

alter table public.expeditions add constraint expeditions_route_id_length check (length(route_id) <= 60);

-- El rescatista recibe los cambios de ruta en tiempo real, igual que las posiciones.
alter publication supabase_realtime add table public.expedition_members;

-- 2. Rutas grabadas: visibles para el grupo y para el rescate -----------------------------------------
-- Antes solo las veía su autor, así que una excursión por una ruta grabada llegaba a AndesSAR sin trazado.
create function public.route_shared_with_me(route uuid) returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (
    select 1 from public.expeditions e
      left join public.expedition_members m on m.expedition_id = e.id
     where (e.route_id = route::text or m.current_route_id = route::text)
       and (public.is_member(e.id) or (public.is_rescuer() and public.needs_rescue(e.id))))
$$;

create policy "ver rutas de mi grupo o de una excursión que necesita rescate" on public.routes
  for select to authenticated using (public.route_shared_with_me(id));
