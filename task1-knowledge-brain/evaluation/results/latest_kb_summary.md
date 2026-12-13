| config | cases | pass rate | mean quality | median latency ms | p90 latency ms | cost per case USD |
|---|---|---|---|---|---|---|
| retrieval-vector | 27 | 85% | 0.78 | 40 | 49 | 0.00000 |
| retrieval-keyword | 27 | 85% | 0.71 | 49 | 58 | 0.00000 |
| retrieval-hybrid | 27 | 85% | 0.80 | 43 | 61 | 0.00000 |
| gemini-3.1-flash-lite | 27 | 89% | 0.94 | 1780 | 3894 | 0.00069 |
| gemini-3.5-flash-lite | 27 | 89% | 0.91 | 953 | 1794 | 0.00064 |

Failures:
- retrieval-vector KB-016: expected [12000004233] not in top 6
- retrieval-vector KB-024: best similarity 0.7517 >= gate 0.6
- retrieval-vector KB-025: best similarity 0.7447 >= gate 0.6
- retrieval-vector KB-026: best similarity 0.7214 >= gate 0.6
- retrieval-keyword KB-016: expected [12000004233] not in top 6
- retrieval-keyword KB-024: best similarity 0.7517 >= gate 0.6
- retrieval-keyword KB-025: best similarity 0.7097 >= gate 0.6
- retrieval-keyword KB-026: best similarity 0.7136 >= gate 0.6
- retrieval-hybrid KB-016: expected [12000004233] not in top 6
- retrieval-hybrid KB-024: best similarity 0.7517 >= gate 0.6
- retrieval-hybrid KB-025: best similarity 0.7447 >= gate 0.6
- retrieval-hybrid KB-026: best similarity 0.7136 >= gate 0.6
- gemini-3.1-flash-lite KB-006: no correct citation
- gemini-3.1-flash-lite KB-016: no correct citation
- gemini-3.1-flash-lite KB-024: answered an unanswerable question (answered)
- gemini-3.5-flash-lite KB-016: no correct citation
- gemini-3.5-flash-lite KB-017: error: answer model unavailable: ClientError 429
- gemini-3.5-flash-lite KB-024: answered an unanswerable question (answered)