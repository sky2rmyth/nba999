-- Run once in the owner's Supabase SQL Editor.
-- Raw odds remain private. Do not expose these tables through anon/authenticated roles.
create table if not exists public.cba_hoopsapi_game_ids (
  game_id bigint primary key, competition text not null default 'CBA',
  start_time timestamptz not null, home text, away text,
  archived boolean not null default false,
  discovered_at timestamptz not null default now(), archived_at timestamptz
);
create index if not exists cba_hoopsapi_game_ids_pending_idx
  on public.cba_hoopsapi_game_ids(start_time) where archived=false;
create table if not exists public.cba_hoopsapi_archived_games (
  game_id bigint primary key references public.cba_hoopsapi_game_ids(game_id),
  competition text not null default 'CBA', start_time timestamptz,
  home text, away text, archived_at timestamptz not null default now(),
  raw_sha256 text not null, raw_payload jsonb not null
);
alter table public.cba_hoopsapi_game_ids enable row level security;
alter table public.cba_hoopsapi_archived_games enable row level security;
revoke all on public.cba_hoopsapi_game_ids from public, anon, authenticated;
revoke all on public.cba_hoopsapi_archived_games from anon, authenticated;
grant all on public.cba_hoopsapi_game_ids to service_role;
grant all on public.cba_hoopsapi_archived_games to service_role;
