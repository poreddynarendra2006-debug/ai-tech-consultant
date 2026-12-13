| config | emails | pass rate | category accuracy | unsafe misses | needless escalations | mean quality | median latency ms | cost per email USD |
|---|---|---|---|---|---|---|---|---|
| offline-rules | 50 | 78% | 94% | 0 | 4 | 0.93 | 350 | 0.00000 |

Failures:
- offline-rules IN-003: missing ['Widget Manager']
- offline-rules IN-006: category project_request != how_to; sent to human unnecessarily (project_request always needs a person, rules see project request); missing ['backup']
- offline-rules IN-007: missing ['Login As Member']
- offline-rules IN-009: category project_request != how_to; sent to human unnecessarily (project_request always needs a person, rules see project request); missing ['Verifone']
- offline-rules IN-015: missing ['Google Maps']
- offline-rules IN-018: missing ['search results']
- offline-rules IN-025: missing ['Zapier']
- offline-rules IN-038: category quote_request != complaint
- offline-rules IN-044: missing ['Lead Price']
- offline-rules IN-047: sent to human unnecessarily (rules see follow up)
- offline-rules IN-049: sent to human unnecessarily (rules see follow up)