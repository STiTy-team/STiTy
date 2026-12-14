# Hard-coded rules in production components (section 9.2, rung 6)

## HACK: AS-02 commit language dropped when the text uses two configured alphabets

- Where: `core/components/transcription/cohere/transcriber.py` `written_in_several` / `commit_language`, using the
  repo's per-language alphabet table `core/utils/langs.py` `alphabet_ratio` (ko, ja, zh, en known).
- Failure it covers: in longform runs one commit can hold two speakers in two languages ("Because if you're adding
  another QA cycle, QA 한 사이클 더 돌리면…"); with an en label the cascade passes it through untranslated. With the
  rule such a commit has no language and is translated as before AS-02. Dev: 4 item-level and 14 longform commits.
- Evidence: agent/runs/1214-213706-AS-02B-devlong-fast (without the rule: 4 target-labelled commits with Hangul)
  vs agent/runs/1214-214519-AS-02-devlong-fast (0).
- Rung 2-5 replacement: a word-level language signal from the model (language-slot reading per word span via
  word timestamps), or splitting commits at speaker/language changes (SP-*), so no commit mixes languages.
- Test: `test_commit_written_in_two_configured_alphabets_gets_no_language` in
  core/components/transcription/cohere/test_language.py.
