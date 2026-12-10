| config | cases | pass rate | mean quality | median latency ms | p90 latency ms | cost per case USD |
|---|---|---|---|---|---|---|
| retrieval-vector | 26 | 88% | 0.81 | 58 | 105 | 0.00000 |
| retrieval-keyword | 26 | 88% | 0.73 | 50 | 87 | 0.00000 |
| retrieval-hybrid | 26 | 88% | 0.83 | 51 | 65 | 0.00000 |
| offline-extractive | 26 | 65% | 0.82 | 54 | 80 | 0.00000 |

Failures:
- retrieval-vector KB-016: expected [12000004233] not in top 6
- retrieval-vector KB-025: best similarity 0.7447 >= gate 0.6
- retrieval-vector KB-026: best similarity 0.7214 >= gate 0.6
- retrieval-keyword KB-016: expected [12000004233] not in top 6
- retrieval-keyword KB-025: best similarity 0.7097 >= gate 0.6
- retrieval-keyword KB-026: best similarity 0.7136 >= gate 0.6
- retrieval-hybrid KB-016: expected [12000004233] not in top 6
- retrieval-hybrid KB-025: best similarity 0.7447 >= gate 0.6
- retrieval-hybrid KB-026: best similarity 0.7136 >= gate 0.6
- offline-extractive KB-002: missing ['URL Permalink']
- offline-extractive KB-004: missing ['refund']
- offline-extractive KB-008: missing ['Login']
- offline-extractive KB-010: no correct citation
- offline-extractive KB-013: no correct citation
- offline-extractive KB-016: no correct citation
- offline-extractive KB-021: no correct citation; missing ['General Settings']
- offline-extractive KB-025: answered an unanswerable question (answered)
- offline-extractive KB-026: answered an unanswerable question (answered)