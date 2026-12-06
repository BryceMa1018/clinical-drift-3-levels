-- see data/README.md
SELECT a.stay_id,
       GREATEST(0, FLOOR(EXTRACT(EPOCH FROM (a.starttime - i.intime))/3600))::int AS hr,
       'abx' AS item,
       1.0 AS value
FROM mimiciv_derived.antibiotic a
JOIN tmp_stays t USING (stay_id)
JOIN mimiciv_icu.icustays i USING (stay_id)
WHERE a.starttime >= i.intime
  AND a.starttime <  i.intime + INTERVAL '3 days';
