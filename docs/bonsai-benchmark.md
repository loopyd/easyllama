# Bonsai cache benchmark on the RTX 5090

Q8 KV with no context-depth cutoff is the shipped default. In the October 2, 2026 UTC trial,
Q4 KV saved VRAM. Without a cutoff, it decoded code faster than Q8 but slowed math and prose
and changed greedy output. The tested cutoffs slowed all three workloads at 65,536 input tokens.

## Decode at 65,536 input tokens

The test kept embeddings and reranking loaded on the RTX 5090 but idle during timing.
Hindsight was stopped. Each cell reports the mean of two 256-token greedy samples with
thinking disabled. One sample used a cold prompt cache and the other used a cached prompt.

| KV cache | Speculation cutoff in tokens | Code, tokens/s | Math, tokens/s | Prose, tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Q8 | None | 195.2 | 192.4 | 102.0 |
| Q8 | 24,576 | 91.7 | 91.7 | 90.9 |
| Q8 | 32,768 | 92.1 | 92.3 | 92.3 |
| Q8 | 49,152 | 91.3 | 91.3 | 91.7 |
| Q4 | None | 206.6 | 181.3 | 92.1 |
| Q4 | 24,576 | 84.9 | 85.1 | 85.1 |
| Q4 | 32,768 | 83.6 | 83.8 | 83.5 |
| Q4 | 49,152 | 83.9 | 84.7 | 84.5 |

The trial also timed code at 4,096, 24,576, 32,768, and 49,152 input tokens. It timed math and
prose only at 65,536. The timing depth does not change the configured 262,144-token context.
These samples do not establish model accuracy or a useful cutoff beyond 65,536 tokens.

## Retrieval near the context limit

All 154 inference requests completed with no recorded CUDA failures. The set included 24
queued chat checks, eight tool-argument checks, and eight exact retrieval checks at 65,536
input tokens. Both cache types also retrieved the correct value from a 261,888-token prompt.

| KV cache | Free VRAM after the request | Cold prompt throughput |
| --- | ---: | ---: |
| Q8 | 6,773 MiB | 1,329 tokens/s |
| Q4 | 10,778 MiB | 1,440 tokens/s |

Those two requests establish fit and retrieval near the window limit. They do not measure
sustained decode throughput at that depth. A separate check on the restored stack confirmed
that chat, embeddings, and reranking could serve requests at the same time.

## Why the profile uses one chat slot

Earlier tests with multiple active slots exhausted the shared KV cache even when each request
fit within the context limit. The shipped profile runs chat requests one at a time, so each
request can use the full window. The separate embedding and reranking servers can still work
during chat.

For the shipped settings, see the [Bonsai profile](../README.md#bonsai-profile) and the
[Bonsai template](../config/config.bonsai.yml.example).
