"""Research registry: every experiment, every hypothesis tested (for multiple-testing accounting),
and a strategy table with status (candidate / rejected / validated / paper) and reasons."""
from __future__ import annotations

import json
import sqlite3
import time

from qal.core import ROOT

DB = ROOT / "results" / "registry.sqlite"

SCHEMA = """
create table if not exists experiments(
  id integer primary key, ts text, strategy text, family text, variant text, params text,
  split text, metrics text, n_trials_family integer, classification text, data_kind text);
create table if not exists strategies(
  name text primary key, family text, classification text, status text, reason text,
  best_params text, train text, valid text, holdout text, stress text, updated text);
"""


def conn():
    DB.parent.mkdir(exist_ok=True)
    c = sqlite3.connect(DB)
    c.executescript(SCHEMA)
    return c


def _j(x):
    return json.dumps(x, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))


def log_experiment(strategy, family, variant, params, split, metrics, n_trials_family=1,
                   classification="derivative", data_kind="historical_simulation"):
    with conn() as c:
        c.execute("insert into experiments(ts,strategy,family,variant,params,split,metrics,n_trials_family,"
                  "classification,data_kind) values(?,?,?,?,?,?,?,?,?,?)",
                  (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), strategy, family, variant, _j(params), split,
                   _j(metrics), n_trials_family, classification, data_kind))


def set_strategy(name, family, classification, status, reason, best_params=None, train=None, valid=None,
                 holdout=None, stress=None):
    with conn() as c:
        c.execute("insert or replace into strategies values(?,?,?,?,?,?,?,?,?,?,?)",
                  (name, family, classification, status, reason, _j(best_params), _j(train), _j(valid),
                   _j(holdout), _j(stress), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))


def strategies():
    with conn() as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("select * from strategies order by status, name")]


def n_experiments(family=None):
    with conn() as c:
        q = "select count(*) from experiments" + (" where family=?" if family else "")
        return c.execute(q, (family,) if family else ()).fetchone()[0]


def clear_family(family):
    with conn() as c:
        c.execute("delete from experiments where family=?", (family,))
