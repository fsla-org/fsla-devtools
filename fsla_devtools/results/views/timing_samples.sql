-- Every timed call of every stored timing session, in the order taken: one row per sample, with its member's label,
-- arm and cell (`timing_members`), the round and rep it was timed in, its position in that rep's random order, the
-- process of its bundle that ran it (0 in a sample older than the pooling), and its milliseconds by its session's
-- stopwatch (`ms`: the GPU time of one replay of the captured call, the sample's `gpu_ms`; in a sample stored before the
-- stopwatch replayed, its host time, that sample's `ms`). Samples compare only within one session (`target`, `run`).
CREATE VIEW timing_samples AS
SELECT m.target, m.key, m.utc, m.run, m.session, m.member, m.label, m.arm, m.cell, m.canonical_cell, m.level, m.git_sha,
       m.diff_sha256,
       json_extract(x.value, '$.round') AS round,
       json_extract(x.value, '$.rep') AS rep,
       json_extract(x.value, '$.position') AS position,
       COALESCE(json_extract(x.value, '$.process'), 0) AS process,
       COALESCE(json_extract(x.value, '$.ms'), json_extract(x.value, '$.gpu_ms')) AS ms
FROM timing_members m JOIN samples s ON s.label = m.target AND s.run = m.run, json_each(s.output, '$.samples') x
WHERE json_extract(x.value, '$.member') = m.member;
