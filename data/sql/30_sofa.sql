SELECT s.stay_id, s.hr, s.sofa_24hours AS sofa
FROM mimiciv_derived.sofa s
JOIN tmp_stays t USING (stay_id);
