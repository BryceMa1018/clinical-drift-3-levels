-- see data/README.md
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
