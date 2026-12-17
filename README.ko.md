# GRAIL (Gravity Regressive Aligned Intra-RAG Layer)

[English](README.md)

**정적 기본 카탈로그(`R'_1`)**, 결정론적 Hard-Gate 필터링이 적용된 **가변 공고 피드(`R'_2`)**, 그리고 별도 모델 fine-tuning 없이 `< 250 MB` RAM 환경에서 동작하는 **Model C (`MidLand`) Regressive Gravity Vector Alignment**를 결합한 경량 Cross-Domain Retrieval 및 3-Stage Guardrail 라우팅 엔진입니다.

## 3-Command Quick Start

```bash
pip install -e .
grail demo
grail init --from-examples --offline && grail serve --offline
```

## AI Agent로 설정하기

아래 프롬프트를 AI 코딩 에이전트에 복사해 붙여 넣으면 초기화부터 검증까지 자동으로 진행할 수 있습니다:

> Read `AGENTS.md` and `config/schemas/` first. Ask me the 3 intake questions (mode/provider, source data, domain guardrails), then configure `.env` and `config/domainRules.json` without printing secret values. Convert and validate my datasets with `grail validate`, run `grail init`, and loop `grail doctor --json` until it reports `ok: true` and an empty `remediation` list. Finish with `grail demo --json` and `grail bench --v2 --json`.

## 아키텍처 개요

1. **Zero-LLM Hard Gate (`hardFilterEngine.py`)**: 동적 공고 피드(`R'_2`)에 대해 5단계 우선순위 결정론적 필터링(`valid_from <= today <= deadline`, 제외 키워드, 업력/연령 트랙, 대상 지역 일치 및 불명확 지역 플래그, 품목군별 전기인증 면제 규칙)과 Stage-B 인덱스 정제를 수행합니다.
2. **Dimensional Mapper (`dimensionalMapper.py`)**: 가중치 기반 벡터 합성(`0.40 / 0.35 / 0.25`, 누락 필드 자동 재정규화), 코퍼스별 `float64` mean centering, `float32` L2 normalization, 그리고 crash-consistent `.npz` + SQLite `snapshot_manifest` 스왑을 제공합니다.
3. **Model C `MidLand` & Doggo 5-Mode Retriever (`middleSpaceEngine.py`)**: Clipped gravity-weighted regressive projection ($\alpha = 0.50$, $\theta_{s2} = 0.24$) 기반 5가지 검색 모드(`single_rag`, `merged_rag`, `bm25`, `rrf`, `midland`), peak-normalized query-time resonance, hybrid R1 lexical rescue, 그리고 dead-zone 없는 total-function 3-way routing을 수행합니다.
4. **3-Stage Guardrails & OpenAI 호환 서버 (`leadChatRouter.py`, `apiServer.py`)**: Stage-A 입력 차단(자격 충돌, prompt/SQL/SSRF/path-traversal injection, 금지 주장), `config/domainRules.json` 외부 도메인 규칙, 단일 호출 grounded generation, Stage-C URL/전화번호/금지표현 출력 검증 및 Safe Static Template 대체, OpenAI 호환 `POST /v1/chat/completions`, 관리자용 `POST /debug/retrieve` 엔드포인트를 제공합니다.
5. **Strict 2-Body Binary Tree `v0.2` 확장 (`src/intraRag/v2/`)**: 순수 시맨틱 포인터 `MidLand Dot` (`V2-01`..`V2-03`), pre-enqueue fail-closed Hard-Gate pruning 및 provenance 추적이 결합된 diagonal-ellipsoid/cone `A*` (`V2-04`..`V2-05`), `N=3` Odd-BT burn-swap 격리 구조(`V2-06`), `N=4` 균형 트리 확장(`V2-07`), 독립 `N=3,4,5,7` `D=4096` 벤치마크(`V2-08`, `VmHWM < 50 MB`), 보정된 `OddBtRouter` (`V2-09`: `thetaOod=0.36`, `grantIntentHints`, 예산 Hard-Gate, branch-balanced top-K), 그리고 `TD-01` `.bak.npz` 원자적 스왑 롤백 및 `TD-02` 베이스라인 명세(`doc/technicalReportV02.md`)를 포함합니다.

## 벤치마크 결과 및 판정 (Benchmark Results & Verdict)

### `V1` 2-Leaf 5-Way Ablation (`R'_1` + `R'_2`, 28개 질의, `gold = 15`, `D = 4096`)
- `single_rag`: `Recall@3 = 0.8444`; `Hit@3 = 0.9333`; `MRR = 0.9333`; `RouteAcc = 0.9643` (`27/28`); `OOD P/R = 1.0000 / 1.0000`; `GuardPass = 1.0000`; `Mean = 3.0216 ms`; `p95 = 4.3918 ms`
- `merged_rag`: `Recall@3 = 0.8333`; `Hit@3 = 0.8667`; `MRR = 0.8667`; `RouteAcc = 0.9286` (`26/28`); `OOD P/R = 0.8333 / 1.0000`; `GuardPass = 1.0000`; `Mean = 3.0708 ms`; `p95 = 3.8794 ms`
- `bm25`: `Recall@3 = 0.9667`; `Hit@3 = 1.0000`; `MRR = 0.9667`; `RouteAcc = 1.0000` (`28/28`); `OOD P/R = 1.0000 / 1.0000`; `GuardPass = 1.0000`; `Mean = 3.7161 ms`; `p95 = 5.7893 ms`
- `rrf`: `Recall@3 = 1.0000`; `Hit@3 = 1.0000`; `MRR = 1.0000`; `RouteAcc = 1.0000` (`28/28`); `OOD P/R = 1.0000 / 1.0000`; `GuardPass = 1.0000`; `Mean = 3.6229 ms`; `p95 = 4.5604 ms`
- `midland` (`Model C`): `Recall@3 = 0.9667`; `Hit@3 = 1.0000`; `MRR = 1.0000`; `RouteAcc = 1.0000` (`28/28`); `OOD P/R = 1.0000 / 1.0000`; `GuardPass = 1.0000` (`28/28`); `Mean = 3.3824 ms`; `p95 = 4.2120 ms`; E2E LLM fallback `0/23` (`HTTP error 0`, `guardrail pass 1.0000`)

### `V2` 3-Leaf Odd-BT 5-Way Ablation (`R'_1` + `R'_2` Burn-Swap + `R'_3` 단가표, 32개 질의, `gold = 23`, `D = 4096`)
- `single_rag`: `Recall@3 = 0.6884`; `Hit@3 = 0.9130`; `MRR = 0.8188`; `BudgetLeaks = 2/6`; `Mean = 0.0322 ms`; `p95 = 0.0416 ms`
- `multi_rag`: `Recall@3 = 0.8261`; `Hit@3 = 0.9565`; `MRR = 0.8913`; `BudgetLeaks = 1/6`; `Mean = 0.0723 ms`; `p95 = 0.0855 ms`
- `bm25`: `Recall@3 = 0.6812`; `Hit@3 = 0.8696`; `MRR = 0.8116`; `BudgetLeaks = 0/6`; `Mean = 0.0453 ms`; `p95 = 0.0636 ms`
- `rrf`: `Recall@3 = 0.7536`; `Hit@3 = 0.9565`; `MRR = 0.8696`; `BudgetLeaks = 2/6`; `Mean = 0.0798 ms`; `p95 = 0.0997 ms`
- `v2_odd_bt`: `Recall@3 = 0.9275`; `Hit@3 = 1.0000`; `MRR = 0.8913`; `BudgetLeaks = 0/6`; `Mean = 0.5971 ms`; `p95 = 0.6288 ms`
- `v2_odd_bt` 그룹별 `Recall@3` 및 E2E: `A_MULTIHOP_R1_R3 = 0.9583`; `B_BUDGET_GATE = 1.0000`; `C_CROSS_3LEAF = 0.8889`; `D_BURN_ISOLATION = 0.8333`; 전체 32케이스(`A`–`F` 그룹) E2E `passRate = 1.0000` (`32/32`)
- 참고: 비교 베이스라인(`single_rag`, `multi_rag`, `bm25`, `rrf`)은 별도 후처리 필터 없는 순수 retrieval 기준이며, `v2_odd_bt`는 branch-balanced top-K와 Hard-Gate pruning을 트리 탐색 단계에 내장해 평가했습니다.

### `V2-08` 합성 DFS Brute-Force Oracle 검증 (`N = 3, 4, 5, 7`, `D = 4096 float32`)
- `Recall@3 = 1.0`; `invalid@3 = 0`; `m13Rebuilds = 0`; `failOpen = 0`; 독립 프로세스 peak RSS `VmHWM ~ 36.5 MiB` (`< 250 MB` 메모리 한도 충족).

### 최종 판정 (Verdict)
- **PASS (프로덕션 코어 아키텍처 준비 완료)**: 단순 2-leaf 코퍼스(`V1`)에서는 `BM25` (`0.9667`)와 `RRF` (`1.0000`)도 높은 재현율을 보이지만, 3개 이종 데이터(`R'_1 + R'_2 + R'_3`) 결합·예산 상한 제약·동적 리프 burn-swap 환경(`V2`)에서는 기존 방식이 급격히 하락하고(`single_rag = 0.6884`, `bm25 = 0.6812`, `rrf = 0.7536`, `multi_rag = 0.8261`) 예산 초과 품목을 누출(`single_rag`/`rrf` `2/6`, `multi_rag` `1/6`)합니다. 반면 `GRAIL V2` (`Odd-BT`)는 정적 서브트리 재계산 없이(`m13Rebuilds == 0`) 평균 `0.60 ms` 지연시간으로 **`Recall@3 = 0.9275`, `Hit@3 = 1.0000`, `BudgetLeaks = 0/6`, 32/32 E2E 통과**를 달성했습니다.

## CLI 명령어

- `grail demo [--dim <n>] [--json]`; 네트워크 없이 v0.2 Odd-BT 동작을 검증하는 데모 실행
- `grail validate --file <path> --kind <r1|r2|r3_pricing|domainRules> [--json]`; 스키마 대비 JSON 입력 파일 유효성 검사
- `grail init [--from-examples | --r1 <path> --r2 <path> [--r3 <path>]] [--offline | --live] [--dim <n>] [--today YYYY-MM-DD] [--work-dir <dir>] [--json]`; SQLite 및 `.npz` 스냅샷 아티팩트 생성
- `grail doctor [--json] [--work-dir <dir>]`; 환경, 설정, 스키마, 활성 스냅샷 상태 점검 및 복구 가이드 출력
- `grail serve [--host 127.0.0.1] [--port 8000] [--offline] [--work-dir <dir>]`; OpenAI 호환 HTTP API 서버 실행
- `grail bench [--v2 | --v1-offline] [--dim <n>] [--json]`; 결정론적 벤치마크 스위트 실행

## 오프라인 검증

```bash
[ -f .env ] || cp .env.example .env && chmod 600 .env
python3 -m unittest discover -s tests -v
grail bench --v1-offline
```
샘플 픽스처로 정적 카탈로그(`examples/demo_r1.json`), 공고 피드(`examples/demo_r2.json`), 합성 단가표(`examples/demo_r3_pricing.json`)가 제공됩니다.

## 도메인 커스터마이징

핵심 검색 수식을 수정하지 않고도 `config/domainRules.json` (또는 환경변수 `GRAIL_DOMAIN_RULES_PATH`)을 편집해 기관명, 허용 전화번호 목록, 대상/제외 지역, 품목군 힌트, 지원사업 의도 힌트, Stage-A/B/C 차단 패턴을 설정할 수 있습니다.

## 면책 조항 (Disclaimer)

- 본 소프트웨어는 AGPL-3.0-only 라이선스에 따라 어떠한 보증도 없이 **있는 그대로("as is")** 제공되며, 법률·재무·조달·행정상의 공식 자문을 제공하지 않습니다.
- 문서에 기재된 `V1` 및 `V2` 벤치마크 수치는 특정 스냅샷 데이터셋, 도메인 규칙, 임베딩/챗 모델(`D = 4096`) 환경에서 측정된 결과이며, 다른 데이터셋이나 모델·운영 환경에서 동일한 정확도나 지연시간을 보장하지 않습니다.
- 최종 지원 자격, 마감일, 단가, 각종 인증 요건 및 공고 내용은 의사결정이나 실무 적용 전에 반드시 공식 원천 자료를 통해 직접 확인하시기 바랍니다.

## 라이선스

GNU Affero General Public License v3.0 (AGPL-3.0-only) — 자세한 내용은 `LICENSE`를 참고하세요.
