-- Accepted calls in independent sessions. Round and rep are local to the process.
CREATE VIEW timing_samples AS
SELECT m.target, m.protocol, m.key, m.utc, m.run, m.session, m.member, m.label, m.arm, m.cell, m.canonical_cell, m.level, m.git_sha,
       m.diff_sha256,
       json_extract(x.value, '$.round') AS round,
       json_extract(x.value, '$.rep') AS rep,
       json_extract(x.value, '$.process') AS process,
       json_extract(x.value, '$.gpu_ms') AS ms
FROM timing_members m JOIN samples s ON s.label = m.target AND s.run = m.run AND s.key = m.key, json_each(s.output, '$.samples') x
WHERE json_extract(x.value, '$.member') = m.member;
