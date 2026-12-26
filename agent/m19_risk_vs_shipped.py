"""M19: does the M9 risk score beat the confirmation rules that already ship? CPU replay, dev traces only.

DECISION RULE (committed before any comparison number was computed)
  A sentence is WRONG when its words, ignoring case and punctuation, differ from what the recorded
  three-hearing decode finally confirmed. SAVED is seconds earlier than that decode, 0 when wrong.
  Primary arm: shipped rules OR risk score. The score is refitted on training recordings, on the sentence
  ends the shipped rules had not confirmed. Its limit is the one that saves most on the training
  recordings with no more wrong sentences there than the shipped rules alone.
  Second arm, same conditions: risk score instead of the shipped early rules.
  Test A: fit on northstar (4 scenes), test on YouTube v3 dev (4 videos).
  Test B: leave one recording out over all 8 recordings, pooled.
  WIRE IT only if one arm meets all of these in BOTH tests:
    1. the paired 95% interval of extra seconds saved per sentence over the shipped rules excludes 0,
       resampling recordings and resampling sentences;
    2. the mean extra saving is at least 0.1 s per sentence;
    3. it has no more wrong sentences than the shipped rules.
  Otherwise the score is dropped. False sentence ends (a full stop the final text does not have) and the
  best limit picked on the test data itself are reported but cannot turn a fail into a pass.

LIMIT: replay is exact only until a rule changes the forced prefix. After that the recorded decodes were made
with a shorter prefix than the live system would have used.

usage: bench/.venv/bin/python agent/m19_risk_vs_shipped.py --logs <main checkout>/agent/logs --out <json>
"""
