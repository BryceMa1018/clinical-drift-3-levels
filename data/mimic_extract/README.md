# The MIMIC-IV treatment extract

Two tables pulled from the source database and filtered to the 9,976 admissions of the delivered
cohort. Both were produced after loading the delivery's stay list into a temporary table:

```sql
CREATE UNLOGGED TABLE tmp_stays (stay_id BIGINT, subject_id BIGINT, hadm_id BIGINT);
-- then import the delivery's manifest: stay_id, subject_id, hadm_id
```

## `abx_long.csv`

```sql
SELECT a.stay_id,
       GREATEST(0, FLOOR(EXTRACT(EPOCH FROM (a.starttime - i.intime))/3600))::int AS hr,
       'abx' AS item,
       1.0 AS value
FROM mimiciv_derived.antibiotic a
JOIN tmp_stays t USING (stay_id)
JOIN mimiciv_icu.icustays i USING (stay_id)
WHERE a.starttime >= i.intime
  AND a.starttime <  i.intime + INTERVAL '3 days';
```

13,018 rows across 4,594 admissions. 46% of the cohort receives an antibiotic within 24 hours.

## `fluid_long.csv`

```sql
SELECT i.stay_id,
       GREATEST(0, FLOOR(EXTRACT(EPOCH FROM (ie.starttime - i.intime))/3600))::int AS hr,
       COALESCE(ie.ordercategoryname, 'unknown') AS cat,
       'fluid_ml' AS item,
       SUM(ie.amount) AS value
FROM mimiciv_icu.inputevents ie
JOIN tmp_stays t            ON t.stay_id = ie.stay_id
JOIN mimiciv_icu.icustays i ON i.stay_id = ie.stay_id
JOIN mimiciv_icu.d_items di ON di.itemid = ie.itemid
WHERE lower(ie.amountuom) = 'ml'
  AND di.label ~* '(nacl 0\.9|lactated|ringer|plasmalyte|normosol|crystalloid)'
  AND di.label !~* 'flush'
  AND ie.amount > 0
  AND ie.starttime >= i.intime
  AND ie.starttime <  i.intime + INTERVAL '3 days'
GROUP BY i.stay_id, hr, cat;
```

The `ordercategoryname` column is kept because it separates resuscitation from maintenance:

| category | rows | median mL | used |
|---|---|---|---|
| 01-Drips | 28,865 | 15 | no, carrier |
| 02-Fluids (Crystalloids) | 16,783 | 250 | no, mostly maintenance |
| **03-IV Fluid Bolus** | **3,856** | **500** | **yes** |
| 08-Antibiotics (IV) | 2,926 | 100 | no, diluent |
| 16-Pre Admission/Non-ICU | 2,344 | 2,400 | no, before ICU admission |

## Two mistakes worth recording

**The unit is `mL`, not `ml`.** The first two attempts returned zero rows because the filter
`amountuom = 'ml'` is case sensitive. Use `lower()`.

**`stay_id` is ambiguous between `inputevents` and `icustays`.** A join written as
`JOIN icustays i ON ie.stay_id = i.stay_id ... JOIN tmp_stays USING (stay_id)` fails with
`SQL state 42702` because the two `stay_id` columns are still distinct; both joins have to be
written with explicit `ON` clauses.
