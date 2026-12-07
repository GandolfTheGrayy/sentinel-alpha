import subprocess
from datetime import date, datetime, timedelta, timezone

from sentinel.learn.publish import PLAN_KEY, build_journal, commit_message, plan_for_day, publish, slot_due, todays_plan
from sentinel.store.db import Database, to_iso
from sentinel.util.clock import NY, to_ny

NOW = datetime(2026, 10, 8, 21, 0, tzinfo=timezone.utc)  # 17:00 New York


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def _seed(db: Database) -> None:
    exit_ts = to_iso(NOW - timedelta(hours=2))
    db.execute("INSERT INTO trades(variant_id,family,symbol,side,qty,entry_ts,entry_price,exit_ts,exit_price,pnl,pnl_r,fees,hold_minutes,exit_reason) "
               "VALUES('orb#1','breakout_orb','AAPL','long',10,?,100,?,103,30.0,1.5,0,120,'target')", (to_iso(NOW - timedelta(hours=4)), exit_ts))
    db.execute("INSERT INTO trades(variant_id,family,symbol,side,qty,entry_ts,entry_price,exit_ts,exit_price,pnl,pnl_r,fees,hold_minutes,exit_reason) "
               "VALUES('squeeze#2','squeeze','MSFT','long',5,?,200,?,196,-20.5,-1.0,0,60,'stop')", (to_iso(NOW - timedelta(hours=3)), exit_ts))
    # an old trade outside the window must not count
    db.execute("INSERT INTO trades(variant_id,family,symbol,side,qty,entry_ts,entry_price,exit_ts,exit_price,pnl,pnl_r,fees,hold_minutes,exit_reason) "
               "VALUES('orb#1','breakout_orb','SPY','long',1,?,400,?,401,999,1,0,10,'target')", (to_iso(NOW - timedelta(days=3)), to_iso(NOW - timedelta(days=2))))
    db.insert_variant({"id": "orb#1", "family": "breakout_orb", "name": "orb", "params": {}, "status": "active", "status_reason": None, "origin": "seed", "parent_id": None,
                       "markets": ["equities"], "timeframe": "5m", "is_control": False, "allocation": 0.4, "notes": None})
    db.add_event("tournament", "orb#1: incubating -> active (n=30, CI above zero)", "info", ts=to_iso(NOW - timedelta(hours=1)))
    db.add_event("risk", "daily loss 3.10% >= pause limit; no new entries today", "warn", ts=to_iso(NOW - timedelta(hours=1)))
    for i in range(3):
        db.add_event("risk", 'entry order failed orb#1 IWM: {"code":40310000,"message":"insufficient qty"}', "error", ts=to_iso(NOW - timedelta(minutes=50 - i)))
    for h in (30, 6, 1):
        db.add_equity_snapshot(to_iso(NOW - timedelta(hours=h)), 95_000.0 + h, 50_000.0, None, {})
    rid = db.insert_run("analyst", "sonnet", "digest")
    db.update_run(rid, status="ok", cost_usd=0.44, num_turns=7, analysis_md="# Findings\n\nsqueeze has no edge.")
    pid = db.insert_proposal(rid, "retire", "squeeze#2", {"type": "retire"}, "no edge")
    db.update_proposal(pid, status="rejected", decision_reason="fails the 15-trade backtest gate")


STATUS = {"mode": "paper", "engine": {"running": True, "paused": False, "halted": False},
          "account": {"equity": 95_000.0, "day_pnl": -120.5, "day_pnl_pct": -0.127, "week_pnl": 300.0, "week_pnl_pct": 0.3, "total_pnl": -5000.0, "total_pnl_pct": -5.0,
                      "starting_equity": 100_000.0, "open_positions": 2, "gross_exposure_pct": 12.5},
          "population": {"active": 3, "incubating": 1}, "budget": {"week_spent_usd": 1.25, "weekly_cap_usd": 12.5}}


def _repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "lab@example.invalid")
    _git(repo, "config", "user.name", "Sentinel lab")
    return repo


def test_plan_is_bounded_spread_and_deterministic(settings):
    cfg = settings.publish.model_copy(update={"commits_per_day_min": 1, "commits_per_day_max": 20, "window": "06:00-23:30"})
    counts = set()
    for i in range(60):
        day = date(2026, 1, 1) + timedelta(days=i)
        slots = plan_for_day(day, cfg)
        assert slots == plan_for_day(day, cfg) and slots == sorted(slots)
        assert 1 <= len(slots) <= 20
        for s in slots:
            local = s.astimezone(NY)
            assert local.date() == day and 6 <= local.hour and (local.hour, local.minute) <= (23, 30)
        counts.add(len(slots))
    assert len(counts) > 5  # the count really varies from day to day
    assert plan_for_day(date(2026, 1, 1), cfg.model_copy(update={"commits_per_day_min": 3, "commits_per_day_max": 3})).__len__() == 3


def test_build_journal_covers_the_last_day(settings, tmp_path):
    db = Database(tmp_path / "j.db")
    _seed(db)
    md, facts = build_journal(db, settings, STATUS, NOW)
    assert facts["day"] == "2026-10-08" and facts["n_trades"] == 2 and facts["pnl"] == 9.5 and facts["equity"] == 95_000.0
    assert "| orb#1 | 1 | 1 | +30.00 | +1.50 |" in md and "999" not in md
    assert "orb#1: incubating -> active" in md and "**warn** risk" in md
    assert "×3 **error** risk: entry order failed orb#1 IWM" in md and md.count("insufficient qty") == 0
    assert "### analyst session #1 — ok, $0.44, 7 turns" in md and "#### Findings" in md
    assert "| #1 retire | squeeze#2 | rejected: fails the 15-trade backtest gate |" in md
    assert "| Equity | 95,000.00 |" in md and "| Day P&L | -120.50 (-0.13%) |" in md
    assert "trades/2026-10-08.csv" in md
    assert commit_message(facts, NOW, None) == "journal 2026-10-08 17:00 ET: 2 new trades, +9.50 P&L, equity 95,000; analyst #1: 1 proposals, 0 accepted"
    assert commit_message(facts, NOW, to_iso(NOW), "analyst session #1: 1 proposals, 0 accepted") == "analyst session #1: 1 proposals, 0 accepted; journal 2026-10-08 17:00 ET: no new trades, equity 95,000"


def test_publish_commits_journal_data_and_memory_only(settings, tmp_path):
    repo = _repo(tmp_path)
    lab = repo / "lab"
    lab.mkdir()
    (lab / "memory.md").write_text("## Lab memory\n- squeeze is the worst family\n", encoding="utf-8")
    (repo / "unrelated.py").write_text("x = 1\n", encoding="utf-8")  # work in progress that must stay out of the commit
    db = Database(tmp_path / "p.db")
    _seed(db)

    res = publish(db, settings, STATUS, NOW, log=lambda m: None, push=False, lab_dir=lab, repo=repo, force=True)
    assert res["committed"] and not res["pushed"] and res["sha"]
    assert _git(repo, "log", "--format=%s", "-1").strip() == res["message"]
    committed = set(_git(repo, "ls-tree", "-r", "--name-only", "HEAD").split())
    assert committed == {"lab/journal/2026-10-08.md", "lab/journal/README.md", "lab/trades/2026-10-08.csv", "lab/equity.csv", "lab/memory.md"}
    csv_text = (lab / "trades" / "2026-10-08.csv").read_text(encoding="utf-8")
    assert csv_text.startswith("exit_ts,entry_ts,variant_id,") and csv_text.count("\n") == 3 and "SPY" not in csv_text
    equity = (lab / "equity.csv").read_text(encoding="utf-8").strip().splitlines()
    assert equity[0] == "date,ts,equity,cash,benchmark" and len(equity) == 3 and equity[-1].startswith("2026-10-08,") and equity[-1].split(",")[2] == "95001.0"
    index = (lab / "journal" / "README.md").read_text(encoding="utf-8")
    assert "- [2026-10-08](2026-10-08.md) — 2 trades, +9.50 P&L, equity 95,000" in index

    # same moment, nothing new: no empty commit
    again = publish(db, settings, STATUS, NOW, log=lambda m: None, push=False, lab_dir=lab, repo=repo, force=True)
    assert not again["committed"] and again["reason"] == "no changes"

    # later with a new trade: the message counts only what is new since the last commit
    db.execute("INSERT INTO trades(variant_id,family,symbol,side,qty,entry_ts,entry_price,exit_ts,exit_price,pnl,pnl_r,fees,hold_minutes,exit_reason) "
               "VALUES('orb#1','breakout_orb','QQQ','long',2,?,500,?,505,10.0,0.5,0,30,'target')", (to_iso(NOW + timedelta(minutes=5)), to_iso(NOW + timedelta(minutes=40))))
    later = publish(db, settings, STATUS, NOW + timedelta(hours=1), log=lambda m: None, push=False, lab_dir=lab, repo=repo, force=True, reason="tournament: 1 lifecycle transition")
    assert later["committed"] and later["message"] == "tournament: 1 lifecycle transition; journal 2026-10-08 18:00 ET: 1 new trades, +10.00 P&L, equity 95,000"
    assert _git(repo, "rev-list", "--count", "HEAD").strip() == "2"


def test_publish_waits_for_a_slot_and_collapses_a_backlog(settings, tmp_path):
    repo = _repo(tmp_path)
    lab = repo / "lab"
    lab.mkdir()
    db = Database(tmp_path / "s.db")
    _seed(db)
    s = settings.model_copy(deep=True)
    s.publish.commits_per_day_min = s.publish.commits_per_day_max = 3
    s.publish.window = "09:00-12:00"
    day_start = datetime(2026, 10, 8, 0, 0, tzinfo=NY)

    early = publish(db, s, STATUS, day_start + timedelta(hours=8), log=lambda m: None, push=False, lab_dir=lab, repo=repo)
    assert not early["committed"] and early["reason"] == "no slot due" and early["next_slot"]
    plan = db.kv_get(PLAN_KEY)
    assert plan["day"] == "2026-10-08" and len(plan["slots"]) == 3 and plan["done"] == 0

    # all three slots are overdue at 13:00: one commit, and every slot counts as served
    late = publish(db, s, STATUS, day_start + timedelta(hours=13), log=lambda m: None, push=False, lab_dir=lab, repo=repo)
    assert late["committed"]
    assert db.kv_get(PLAN_KEY)["done"] == 3
    assert not slot_due(db, s.publish, day_start + timedelta(hours=14))[0]
    again = publish(db, s, STATUS, day_start + timedelta(hours=14), log=lambda m: None, push=False, lab_dir=lab, repo=repo)
    assert not again["committed"] and again["reason"] == "no slot due"

    # the next day draws a fresh plan
    nxt = todays_plan(db, s.publish, day_start + timedelta(days=1, hours=1))
    assert nxt["day"] == "2026-10-09" and nxt["done"] == 0 and len(nxt["slots"]) == 3
    assert all(to_ny(datetime.fromisoformat(x.replace("Z", "+00:00"))).date().isoformat() == "2026-10-09" for x in nxt["slots"])


def test_publish_skips_an_ignored_lab(settings, tmp_path):
    repo = _repo(tmp_path)
    (repo / ".gitignore").write_text("lab-sim/\n", encoding="utf-8")
    lab = repo / "lab-sim"
    db = Database(tmp_path / "i.db")
    res = publish(db, settings, STATUS, NOW, log=lambda m: None, push=False, lab_dir=lab, repo=repo, force=True)
    assert not res["committed"] and res["reason"] == "lab is gitignored"
    assert (lab / "journal" / "2026-10-08.md").exists()
