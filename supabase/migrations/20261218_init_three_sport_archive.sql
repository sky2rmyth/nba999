-- V9 Three-Sport Archive — Supabase initial schema
-- Apply in Supabase SQL Editor or with: supabase db push
-- NBA, CBA and football share infrastructure but remain logically isolated by sport.
begin;

create extension if not exists pgcrypto;

create table if not exists public.sport_counters (
  sport text primary key check (sport in ('NBA','CBA','FOOTBALL')),
  last_value bigint not null default 0
);

insert into public.sport_counters(sport,last_value)
values ('NBA',0),('CBA',0),('FOOTBALL',0)
on conflict (sport) do nothing;

create or replace function public.next_match_code(p_sport text)
returns text language plpgsql security definer set search_path = public as $$
declare n bigint; prefix text;
begin
  if p_sport not in ('NBA','CBA','FOOTBALL') then
    raise exception 'Unsupported sport: %', p_sport;
  end if;
  update public.sport_counters
     set last_value = last_value + 1
   where sport = p_sport
   returning last_value into n;
  prefix := case p_sport when 'NBA' then 'NBA' when 'CBA' then 'CBA' else 'FB' end;
  return prefix || '-' || lpad(n::text, 8, '0');
end $$;

create table if not exists public.matches (
  id uuid primary key default gen_random_uuid(),
  sport text not null check (sport in ('NBA','CBA','FOOTBALL')),
  match_code text not null,
  external_match_id text,
  competition text,
  season text,
  home_team text not null,
  away_team text not null,
  scheduled_at timestamptz,
  status text not null default 'scheduled',
  source_url text,
  source_name text,
  captured_at timestamptz not null default now(),
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (sport, match_code),
  unique (sport, external_match_id)
);

create or replace function public.assign_match_code()
returns trigger language plpgsql as $$
begin
  if new.match_code is null or new.match_code = '' then
    new.match_code := public.next_match_code(new.sport);
  end if;
  new.updated_at := now();
  return new;
end $$;
drop trigger if exists trg_matches_assign_code on public.matches;
create trigger trg_matches_assign_code before insert or update on public.matches
for each row execute function public.assign_match_code();

create table if not exists public.odds_snapshots (
  id uuid primary key default gen_random_uuid(),
  sport text not null check (sport in ('NBA','CBA','FOOTBALL')),
  match_id uuid not null references public.matches(id) on delete cascade,
  captured_at timestamptz not null default now(),
  bookmaker text,
  market text not null,
  line numeric,
  home_odds numeric,
  away_odds numeric,
  over_odds numeric,
  under_odds numeric,
  home_handicap numeric,
  draw_odds numeric,
  raw_payload jsonb not null default '{}'::jsonb,
  source_url text,
  created_at timestamptz not null default now()
);

create table if not exists public.predictions (
  id uuid primary key default gen_random_uuid(),
  sport text not null check (sport in ('NBA','CBA','FOOTBALL')),
  match_id uuid not null references public.matches(id) on delete cascade,
  match_code text not null,
  model_version text not null,
  predicted_at timestamptz not null default now(),
  market text not null,
  selection text,
  probability numeric,
  confidence numeric,
  expected_value numeric,
  recommended boolean not null default false,
  simulation_count integer,
  inputs jsonb not null default '{}'::jsonb,
  output jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);

create table if not exists public.simulation_logs (
  id uuid primary key default gen_random_uuid(),
  sport text not null check (sport in ('NBA','CBA','FOOTBALL')),
  match_id uuid not null references public.matches(id) on delete cascade,
  match_code text not null,
  model_version text not null,
  simulation_type text not null,
  simulation_count integer not null default 0,
  parameters jsonb not null default '{}'::jsonb,
  summary jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);

create table if not exists public.match_results (
  id uuid primary key default gen_random_uuid(),
  sport text not null check (sport in ('NBA','CBA','FOOTBALL')),
  match_id uuid not null references public.matches(id) on delete cascade,
  home_score integer,
  away_score integer,
  result_status text not null default 'pending',
  settled_at timestamptz,
  source_name text,
  raw_payload jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  unique(match_id)
);

create table if not exists public.model_versions (
  id uuid primary key default gen_random_uuid(),
  sport text not null check (sport in ('NBA','CBA','FOOTBALL')),
  model_version text not null,
  algorithm text,
  training_window jsonb not null default '{}'::jsonb,
  metrics jsonb not null default '{}'::jsonb,
  artifact_uri text,
  created_at timestamptz not null default now(),
  unique(sport, model_version)
);

create table if not exists public.training_logs (
  id uuid primary key default gen_random_uuid(),
  sport text not null check (sport in ('NBA','CBA','FOOTBALL')),
  model_version text not null,
  training_started_at timestamptz,
  training_finished_at timestamptz,
  sample_count integer,
  metrics jsonb not null default '{}'::jsonb,
  notes text,
  created_at timestamptz not null default now()
);

create index if not exists idx_matches_sport_date on public.matches(sport, scheduled_at desc);
create index if not exists idx_matches_external on public.matches(sport, external_match_id);
create index if not exists idx_odds_match_time on public.odds_snapshots(match_id, captured_at desc);
create index if not exists idx_predictions_sport_time on public.predictions(sport, predicted_at desc);
create index if not exists idx_predictions_match on public.predictions(match_id, market, predicted_at desc);
create index if not exists idx_simulations_match on public.simulation_logs(match_id, created_at desc);
create index if not exists idx_training_sport_time on public.training_logs(sport, created_at desc);

-- RLS: only service-role/backend access by default. Add explicit user policies later if a UI is introduced.
do $$
declare t text;
begin
  foreach t in array array['sport_counters','matches','odds_snapshots','predictions','simulation_logs','match_results','model_versions','training_logs']
  loop
    execute format('alter table public.%I enable row level security', t);
  end loop;
end $$;

commit;
