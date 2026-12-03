-- Supabase inserta con RETURNING, así que quien se une debe poder ver su fila nueva.
-- is_member() no la ve dentro de la misma sentencia, y unirse fallaba por RLS.
drop policy "ver integrantes del grupo" on public.expedition_members;
create policy "ver integrantes del grupo" on public.expedition_members
  for select to authenticated
  using (user_id = auth.uid() or public.is_member(expedition_id)
         or (public.is_rescuer() and public.has_open_incident(expedition_id)));
