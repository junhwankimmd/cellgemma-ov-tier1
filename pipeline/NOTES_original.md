# 1단 — CellGemma 정확도 평가 · TISCH2 held-out 난소암 코호트

| 단계 | 스크립트 | 환경 | 산출물 |
|---|---|---|---|
| 6 | `s06_build_ov_dataset.py` | CPU (메모리 7GB+) | GEO 원본 6개 CSV → QC·정규화·세포유형 h5ad |
| 7 | `s07_ov_prompts.py` | CPU | `prompts_ov.jsonl`, `ctrl/truth/halfA/halfB/perpatient_*` |
| 8 | `s08_run_tisch.py [N]` | **GPU** | `pred_*.npy`, `generations_ov.jsonl` |
| 9 | `s09_evaluate_ov.py` | CPU | `pearson_delta_ov.csv`, `bootstrap_ov.csv` |

## 설계 요점
- **코호트**: `OV_GSE147082` (Olalekan 외, Cell Rep 2021). 기술보고서 Table A.1의 9개 cross-study held-out 중 하나 — 학습 미포함이 공개돼 있다.
- **군 배정**: GEO series matrix의 `neoadjuvant therapy` 필드. 대조 2명(PT-3232, PT-3401) / 치료 4명(PT-5150, PT-6885, PT-4806, PT-2834).
- **분석 단위**: 세포유형. 7종이 양 군 모두 30세포 이상.
- **조건화**: 미지 맥락 + 미지 교란 → 전역 사전확률(`Mean Global prediction`), 논문의 cross-study 수치와 동일한 레짐.
- **불확실성**: 환자 단위 부트스트랩. 세포 단위 CI는 환자 6명 설계에서 과신이다.
- **상한 2종**: 세포분할(보고서 방식, 0.95로 후함)과 환자분할(0.80, 실제 지배 노이즈 반영).
- **프롬프트 패널**: 저자들의 임상 치료명 문자열이 비공개이므로 5개 변형을 돌려 민감도를 측정값으로 보고.

## 알려진 제약 (논문에 명시할 것)
1. 환자 6명·9,885세포. TISCH2에서 가장 작은 코호트 축.
2. 짝지음이 아닌 **횡단면** 설계(치료군과 대조군이 다른 환자). 2단 `GSE165897`이 짝지은 설계로 이를 보완.
3. PT-2834는 암육종(MMMT)으로 HGSC가 아님 → 제외 민감도 분석 필요.
4. 세포 조성이 환자별로 크게 다름(PT-2834는 95%가 섬유아세포). 세포유형별 분석이 이를 부분적으로만 통제.
5. TISCH2 처리본을 받을 수 없어(tisch.compbio.cn 404) GEO 원본에서 표준 레시피로 **재구성**. 저자들의 전처리와 완전히 동일하다고 보장할 수 없음 — 논문에 명시할 것.
