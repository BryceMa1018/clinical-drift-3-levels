-- see data/README.md
CREATE UNLOGGED TABLE tmp_stays (stay_id BIGINT, subject_id BIGINT, hadm_id BIGINT);
-- then import the delivery's manifest: stay_id, subject_id, hadm_id
