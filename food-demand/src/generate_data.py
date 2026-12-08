#!/usr/bin/env python3
"""
generate_data.py  -  Simulated campus mess dataset (CS351 SE-16).

One row per (open day x meal slot). Demand is built from:
  residents on campus (term size x summer x weekend/exam-weekend/holiday factors)
  x attendance rate for the slot x "favourite meal" boost x event/rain effects
  x log-normal noise.
Everything is SIMULATED; the assumptions are listed in ASSUMPTIONS.md.

Usage:  python src/generate_data.py            (writes data/raw/*.csv)
"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 351
N_RESIDENTS = 600            # ASSUMPTION: students eating at the mess in a full term
DATA_END = date(2026, 12, 7)  # last day with (simulated) records
CAL_START, CAL_END = date(2023, 9, 2), date(2027, 1, 17)  # calendar for features/forecast

# --- academic calendar -------------------------------------------------------------
# 2023-24, 2025-26, 2026-27: copied from the university calendars supplied.
# 2024-25: DERIVED from the 2023-24 and 2025-26 patterns (same week structure, Eid/Ramadan
# dates for Pakistan from news sources) - not an official calendar.
TERMS = [  # name, first mess day, last mess day, size multiplier, summer?
    ("Fall2023",   date(2023, 9, 2),  date(2024, 1, 7),  0.92, False),
    ("Spring2024", date(2024, 1, 21), date(2024, 5, 26), 0.90, False),
    ("Summer2024", date(2024, 6, 9),  date(2024, 8, 17), 1.00, True),
    ("Fall2024",   date(2024, 9, 1),  date(2025, 1, 5),  0.98, False),
    ("Spring2025", date(2025, 1, 19), date(2025, 5, 25), 0.95, False),
    ("Summer2025", date(2025, 6, 15), date(2025, 8, 15), 1.00, True),
    ("Fall2025",   date(2025, 8, 31), date(2026, 1, 4),  1.00, False),
    ("Spring2026", date(2026, 1, 18), date(2026, 5, 24), 0.97, False),
    ("Summer2026", date(2026, 6, 14), date(2026, 8, 13), 1.00, True),
    ("Fall2026",   date(2026, 8, 29), date(2027, 1, 3),  1.04, False),
]
CLOSED = [  # mess closed inside a term (break week + the weekend before it)
    ("mid_semester_break", date(2023, 11, 4),  date(2023, 11, 10)),
    ("eid_fitr_break",     date(2024, 4, 10),  date(2024, 4, 13)),
    ("eid_adha_break",     date(2024, 6, 15),  date(2024, 6, 21)),
    ("mid_semester_break", date(2024, 11, 2),  date(2024, 11, 8)),
    ("eid_fitr_break",     date(2025, 3, 31),  date(2025, 4, 5)),
    ("mid_semester_break", date(2025, 11, 1),  date(2025, 11, 7)),
    ("eid_fitr_break",     date(2026, 3, 22),  date(2026, 3, 28)),
    ("mid_semester_break", date(2026, 10, 31), date(2026, 11, 6)),
]
RAMADANS = [(date(2024, 3, 12), date(2024, 4, 9)),   # excluded (different menu/timings)
            (date(2025, 3, 2),  date(2025, 3, 30)),
            (date(2026, 2, 19), date(2026, 3, 21))]
EXAMS = [  # kind, Monday, last day
    ("midterm", date(2023, 10, 30), date(2023, 11, 3)),
    ("final",   date(2024, 1, 1),   date(2024, 1, 7)),
    ("midterm", date(2024, 3, 18),  date(2024, 3, 22)),   # Ramadan -> no rows
    ("final",   date(2024, 5, 20),  date(2024, 5, 26)),
    ("final",   date(2024, 8, 12),  date(2024, 8, 17)),
    ("midterm", date(2024, 10, 28), date(2024, 11, 1)),
    ("final",   date(2024, 12, 30), date(2025, 1, 5)),
    ("midterm", date(2025, 3, 17),  date(2025, 3, 21)),   # Ramadan -> no rows
    ("final",   date(2025, 5, 19),  date(2025, 5, 25)),
    ("final",   date(2025, 8, 11),  date(2025, 8, 15)),
    ("midterm", date(2025, 10, 27), date(2025, 10, 31)),
    ("final",   date(2025, 12, 29), date(2026, 1, 4)),
    ("midterm", date(2026, 3, 16),  date(2026, 3, 19)),   # Ramadan -> no rows
    ("final",   date(2026, 5, 18),  date(2026, 5, 24)),
    ("final",   date(2026, 8, 10),  date(2026, 8, 13)),
    ("midterm", date(2026, 10, 26), date(2026, 10, 30)),
    ("final",   date(2026, 12, 28), date(2027, 1, 3)),
]
HOLIDAYS = {  # date: (name, campus factor). The mess stays open on all of these.
    date(2023, 12, 25): ("Quaid-e-Azam Day", 0.70),
    date(2024, 7, 16):  ("Ashura", 0.50),
    date(2024, 7, 17):  ("Ashura", 0.50),
    date(2024, 8, 14):  ("Independence Day", 0.80),
    date(2024, 12, 25): ("Quaid-e-Azam Day", 0.70),
    date(2025, 12, 25): ("Quaid-e-Azam Day", 0.70),
    date(2026, 6, 25):  ("Ashura", 0.50),
    date(2026, 6, 26):  ("Ashura", 0.50),
    date(2026, 12, 25): ("Quaid-e-Azam Day", 0.70),
}
# weekend days with classes in lieu of a closed weekday (2024-12-21 is an assumption)
MAKEUP_CLASS_DAYS = {date(2023, 12, 23), date(2024, 7, 20), date(2024, 12, 21),
                     date(2025, 12, 21), date(2026, 12, 20)}
ORIENTATION = {date(2023, 9, 2), date(2023, 9, 3), date(2024, 9, 1), date(2025, 8, 31),
               date(2026, 8, 29), date(2026, 8, 30)}

# --- menu (weekday 0=Mon): (item, category, chicken, rice, favourite) -----------
B, L, D = "Breakfast", "Lunch", "Dinner"
MENU = {
 (0, B): ("Cheese omelette, paratha, tea", "egg_breakfast", 0, 0, 1),
 (0, L): ("Chicken haleem, brown onion, roti", "stew", 1, 0, 1),
 (0, D): ("Sindhi chicken biryani, raita", "rice_special", 1, 1, 1),
 (1, B): ("Chicken sausage, mayonnaise, bread, jam, tea", "bread_breakfast", 1, 0, 1),
 (1, L): ("Red lobia, achar, roti, salad", "lentil_bean", 0, 0, 0),
 (1, D): ("Chicken steam roast, brown rice, chutney, qehwa", "chicken_rice", 1, 1, 0),
 (2, B): ("Aloo paratha, dahi, tea", "paratha_breakfast", 0, 0, 0),
 (2, L): ("Daal masoor sabut, brown rice, cucumber salad", "lentil_rice", 0, 1, 0),
 (2, D): ("Chicken ginger, roti, custard jelly", "chicken_curry", 1, 0, 1),
 (3, B): ("Halwa puri, white chana, tea", "sweet_breakfast", 0, 0, 0),
 (3, L): ("Chicken kofta, roti, fruit", "chicken_curry", 1, 0, 1),
 (3, D): ("Chicken tikka, brown rice, chutney", "chicken_rice", 1, 1, 0),
 (4, B): ("Egg sandwich, tea", "sandwich_breakfast", 0, 0, 0),
 (4, L): ("Sada pulao, shami kabab, raita", "rice_special", 1, 1, 0),
 (4, D): ("Makhni handi (chicken), roti, qehwa", "chicken_curry", 1, 0, 1),
 (5, B): ("Paratha, chicken keema, tea", "paratha_breakfast", 1, 0, 1),
 (5, L): ("Kadhi pakora, roti", "veg_curry", 0, 0, 0),
 (5, D): ("Chicken kabuli pulao, raita, kheer mix", "rice_special", 1, 1, 1),
 (6, B): ("Fried egg, omelette, bread, jam, tea", "egg_breakfast", 0, 0, 1),
 (6, L): ("Daal chana, aloo kofta, roti, chutney", "lentil_veg", 0, 0, 0),
 (6, D): ("Chicken fried savor rice, chutney", "rice_special", 1, 1, 1),
}
BASE_RATE = {B: 0.35, L: 0.55, D: 0.70}   # share of residents eating a slot
FAV_BOOST = 1.25
SUMMER_FACTOR = 0.20                        # "80 percent less" in summer
NOISE_SIGMA = 0.06


def daterange(a, b):
    for i in range((b - a).days + 1):
        yield a + timedelta(days=i)


def build_calendar(rng):
    exam_weekend = {}
    for _, mon, _ in EXAMS:
        for off, flag in ((2, 1), (1, 1), (9, 2), (8, 2)):  # Sat,Sun before / before lab week
            exam_weekend[mon - timedelta(days=off)] = flag
    rows = []
    for day in daterange(CAL_START, CAL_END):
        term = next((t for t in TERMS if t[1] <= day <= t[2]), None)
        status, reason = "open", ""
        if any(a <= day <= b for a, b in RAMADANS):
            status, reason = "excluded", "ramadan"
        elif term is None:
            status, reason = "closed", "term_break"
        else:
            for name, a, b in CLOSED:
                if a <= day <= b:
                    status, reason = "closed", name
        exam = next((k for k, a, b in EXAMS if a <= day <= b), "")
        phase = reason if status != "open" else (exam + "_exam" if exam else "classes")
        if status == "open" and day in ORIENTATION:
            phase = "orientation"
        hol = HOLIDAYS.get(day, ("", 1.0))
        rows.append(dict(
            date=day, term=term[0] if term else "", status=status, phase=phase,
            is_exam_week=int(bool(exam)), exam_kind=exam,
            exam_weekend=exam_weekend.get(day, 0), holiday=hol[0],
            makeup_class_day=int(day in MAKEUP_CLASS_DAYS),
            summer=int(bool(term and term[4])), enrol_mult=term[3] if term else 0.0))
    cal = pd.DataFrame(rows)
    # synthetic campus events: a few class-phase weekdays per term
    cal["is_event"] = 0
    for name, *_ in TERMS:
        cand = cal[(cal.term == name) & (cal.status == "open") & (cal.phase == "classes")
                   & (pd.to_datetime(cal.date).dt.dayofweek < 5) & (cal.holiday == "")
                   & (cal.date <= DATA_END)].index
        k = {"Summer2026": 1}.get(name, 5)
        if len(cand):
            cal.loc[rng.choice(cand, size=min(k, len(cand)), replace=False), "is_event"] = 1
    # synthetic rain (monsoon Jul-Aug more likely)
    month = pd.to_datetime(cal.date).dt.month
    p = np.where(month.isin([7, 8]), 0.25, 0.08)
    cal["rainy"] = (rng.random(len(cal)) < p).astype(int)
    return cal


def campus_factor(r, wd, slot):
    """Share of the term's residents who are on campus that day."""
    if r.makeup_class_day:
        f = 0.95
    elif wd == 4:
        f = 0.85 if slot == D else 1.0
    elif wd == 5:
        f = 0.50
    elif wd == 6:
        f = 0.68 if slot == D else 0.50
    else:
        f = 1.0
    if r.exam_weekend and wd >= 5:
        f = 0.93
    if r.is_exam_week:
        f = max(f, 0.90) * (1.03 if wd < 5 else 1.0)
    if r.holiday:
        f *= HOLIDAYS[r.date][1]
    return f


def simulate(cal, rng):
    rows = []
    last_seen = {}   # (weekday, slot) -> last observed demand (for staff planning)
    cur_term = None
    for r in cal[(cal.status == "open") & (cal.date <= DATA_END)].itertuples():
        wd = r.date.weekday()
        pop = N_RESIDENTS * r.enrol_mult * (SUMMER_FACTOR if r.summer else 1.0)
        if r.term != cur_term:   # staff know the new term's rough size, history restarts
            cur_term, last_seen = r.term, {}
        for slot in (B, L, D):
            item, cat, chk, rice, fav = MENU[(wd, slot)]
            rate = BASE_RATE[slot] * (FAV_BOOST if fav else 1.0)
            if r.is_event:
                rate *= {B: 1.0, L: 1.12, D: 1.10}[slot]
            if r.rainy:
                rate *= 0.96
            rate = min(rate, 0.98)
            mu = pop * campus_factor(r, wd, slot) * rate
            demand = min(int(round(mu * rng.lognormal(0, NOISE_SIGMA))), int(pop))
            # historical staff practice: last week's same slot (or last seen) + ~8-15% safety, batches of 10
            prev = last_seen.get((wd, slot), pop * BASE_RATE[slot])
            prep = int(np.ceil(prev * rng.uniform(1.05, 1.15) / 10.0) * 10)
            served = min(demand, prep)
            rows.append(dict(
                date=r.date, day_of_week=r.date.strftime("%A"), meal_slot=slot, menu_item=item,
                menu_category=cat, has_chicken=chk, has_rice=rice, is_favourite=fav,
                term=r.term, phase=r.phase, is_exam_week=r.is_exam_week,
                exam_weekend=r.exam_weekend, holiday=r.holiday, summer=r.summer,
                is_event=r.is_event, rainy=r.rainy, meals_demanded=demand,
                prepared_qty=prep, meals_served=served, leftover=prep - served,
                shortage=demand - served))
            last_seen[(wd, slot)] = demand
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "raw"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cal = build_calendar(rng)
    df = simulate(cal, rng)
    cal.to_csv(out / "calendar.csv", index=False)
    df.to_csv(out / "simulated_dining.csv", index=False)
    menu = pd.DataFrame([dict(weekday=k[0], meal_slot=k[1], menu_item=v[0], menu_category=v[1],
                              has_chicken=v[2], has_rice=v[3], is_favourite=v[4])
                         for k, v in MENU.items()])
    menu.to_csv(out / "menu.csv", index=False)
    print(f"wrote {len(df)} rows ({df.date.min()} .. {df.date.max()}) to {out}")


if __name__ == "__main__":
    main()
