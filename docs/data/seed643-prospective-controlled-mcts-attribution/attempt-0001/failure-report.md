# Seed 643 attempt-0001 failure

**Classification:** failed due to implementation error. No scientific conclusion is available.

The lifecycle launched the frozen attempt from source commit `0bc8e5926e5f563e943797df5253f0a6831a046c` with manifest SHA-256 `8f31a113cdf581054e94e4f0a4e8c6fbdbe7984d1c0eec57d348a91b8822f54b`. It exited with status 1 after 5.737 seconds.

The production runner opened `search-records.jsonl`, `network-expansions.jsonl`, and `simulation-traces.jsonl` in binary mode, then `run_searches` wrote JSON strings. The resulting `TypeError: a bytes-like object is required, not 'str'` occurred on the first search-record write. All three partial JSONL files are empty; `results.json`, `execution-receipt.json`, complete search records, routing/selection traces, and independent scientific verification are absent.

The attempt is preserved without modification. Common lifecycle integrity verification passed with zero declared outputs verified. The external 15-member archive passed inventory/hash verification; archive SHA-256 `1d93eb8bcceb0920558851a24f04866618bf79437d72c1a4e8ecf09cb09dc151`, sidecar SHA-256 `7247d73a183379857210b25b4b3ea85802f68c9255be267ceaa3b9f83adce20d`, member inventory SHA-256 `7adc3cbfe2a3477f5874ca2229c761ef6179172cbf2a6913b1ef5202562bb989`.
