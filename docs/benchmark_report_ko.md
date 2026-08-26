# OpenVLA–LIBERO Spatial–Isaac Sim 벤치마크 보고서

> 작성 기준: 2026-08-26  
> 대상: `OpenVLA-LIBERO-Spatial-IsaacSim`  
> 평가 범위: LIBERO Spatial Task 0–9, Task당 50회

## 시각 요약

![Task별 성공률](../figures/task-success-rate.svg)

![Task별 결과 구성](../figures/failure-breakdown-by-task.svg)

![Task별 진단 히트맵](../figures/task-metric-heatmap.svg)

![XY 오차와 성공률](../figures/xy-error-vs-success.svg)

![카메라 입력 비교](../figures/camera-contract-comparison.png)

위 그림은 최신 `benchmark_report.json`과 `summary.json`의 500개 에피소드 결과를 기준으로 생성했다. 카메라 비교 그림은 제공된 LIBERO·Isaac Sim·OpenVLA 화면 캡처를 정리한 자료이며, 정확한 기하 오차 측정에는 별도 캘리브레이션 로그가 필요하다.

영어 보고서는 [`benchmark_report_en.md`](benchmark_report_en.md)에서 확인할 수 있다. 시스템 구조·재현 명령·액션/관측 계약·성공 판정·실패 분석은 [`architecture.md`](architecture.md), [`reproducibility.md`](reproducibility.md), [`action_observation_contract.md`](action_observation_contract.md), [`success_criteria.md`](success_criteria.md), [`failure_analysis.md`](failure_analysis.md)에서 각각 설명한다.

## 1. 핵심 결과

현재 설정으로 총 500개 에피소드를 실행한 결과, **43회 성공, 457회 실패, 런타임 오류 0회**였다.

| 항목 | 결과 |
|---|---:|
| 총 Task | 10개 (0–9) |
| Task당 에피소드 | 50 |
| 총 에피소드 | 500 |
| 성공 | 43 |
| 실패 | 457 |
| 오류 | 0 |
| 전체 성공률 | **8.6%** |
| 전체 성공률 95% CI | 6.4–11.4% |
| 평균 적용 정책 스텝 | 80.8 |
| 고정 seed | 7 |
| 정책 최대 스텝 | 220 |

가장 높은 성공률은 Task 6의 **44.0%**였고, Task 4·5·7은 성공 사례가 없었다.

현재 결과는 서버가 죽거나 영상 캡처에 실패해서 낮은 것이 아니다. 500개 에피소드 모두 결과가 기록되었으며, 주된 실패는 **타겟 bowl이 plate 위의 유효한 위치와 높이에 도달하지 못한 것**으로 기록되었다.

## 2. Task별 결과

`Timeout`은 `Failure`의 하위 유형이다. 따라서 `Success + Failure = 50`이며, Timeout을 Failure에 다시 더하면 안 된다.

| Task | 타겟 관계 | 에피소드 | 성공 | 실패 | 오류 | Timeout | 성공률 | 95% CI | 평균 적용 스텝 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | plate와 ramekin 사이 | 50 | 6 | 44 | 0 | 5 | 12.0% | 5.6–23.8% | 71.3 |
| 1 | ramekin 옆 | 50 | 2 | 48 | 0 | 3 | 4.0% | 1.1–13.5% | 121.4 |
| 2 | table 중앙 | 50 | 2 | 48 | 0 | 13 | 4.0% | 1.1–13.5% | 100.0 |
| 3 | cookie box 위 | 50 | 5 | 45 | 0 | 4 | 10.0% | 4.3–21.4% | 82.7 |
| 4 | wooden cabinet 상단 drawer 안 | 50 | 0 | 50 | 0 | 1 | 0.0% | 0.0–7.1% | 19.4 |
| 5 | ramekin 위 | 50 | 0 | 50 | 0 | 1 | 0.0% | 0.0–7.1% | 116.5 |
| 6 | cookie box 옆 | 50 | 22 | 28 | 0 | 0 | **44.0%** | 31.2–57.7% | **35.4** |
| 7 | stove 위 | 50 | 0 | 50 | 0 | 2 | 0.0% | 0.0–7.1% | 73.2 |
| 8 | plate 옆 | 50 | 4 | 46 | 0 | 13 | 8.0% | 3.2–18.8% | 131.9 |
| 9 | wooden cabinet 위 | 50 | 2 | 48 | 0 | 2 | 4.0% | 1.1–13.5% | 56.2 |
| **전체** | — | **500** | **43** | **457** | **0** | **44** | **8.6%** | **6.4–11.4%** | **80.8** |

## 3. 실패 유형

실패 457건의 최종 판정 사유는 다음과 같다.

| 판정 사유 | 건수 | 실패 중 비율 |
|---|---:|---:|
| bowl footprint가 plate 위에 있지 않고 support height도 아님 | 418 | 91.5% |
| bowl이 plate support band에서 벗어났거나 아래에 있음 | 29 | 6.3% |
| bowl footprint가 plate 허용 오차 밖임 | 10 | 2.2% |
| **합계** | **457** | **100%** |

종료 이유는 다음과 같다.

| 종료 이유 | 건수 | 의미 |
|---|---:|---|
| `task_success_early` | 43 | 성공 조건을 만족해 조기 종료 |
| `stopped_before_requested_horizon` | 413 | IK 실패 또는 안전 정지 등으로 220스텝 전에 종료 |
| `horizon_timeout` | 44 | 220스텝까지 성공하지 못함 |

### IK와의 관계

- 500개 중 **311개 에피소드(62.2%)**에서 IK 실패가 1회 발생했다.
- IK 실패는 모두 실패 에피소드에서 발생했고, 성공 43개에서는 발생하지 않았다.
- 현재 기본 정책은 `ik_failure_policy=stop`이므로, 한 번의 IK 실패가 조기 종료로 이어질 수 있다.

이는 IK가 매우 중요한 병목이라는 강한 상관관계를 보여준다. 다만 IK 실패가 독립적인 원인이라기보다, OpenVLA가 생성한 target pose가 현재 Isaac Sim의 좌표·자세·도달 가능 영역과 어긋난 결과일 가능성도 함께 확인해야 한다.

## 4. 성공 판정 기준

현재 성공 판정은 bowl을 단순히 들어 올리는 것으로 끝나지 않는다. 성공 ZIP의 `episode_result.json`에서 다음 조건을 모두 확인한다.

- bowl footprint가 plate의 허용 영역 안에 있음
- bowl이 plate의 support height에 있음
- bowl이 안정적으로 지지됨
- gripper가 release 명령을 수행함
- gripper가 열린 상태임
- bowl을 놓은 뒤 gripper가 bowl 위로 최소 0.04 m 이상 clear함
- release 후 bowl이 안정적으로 유지됨

대표 성공 결과의 판정 문구는 다음과 같다.

```text
target bowl is resting on the plate and gripper is released and clear
```

따라서 이번 벤치마크에서 성공으로 기록된 43회는 “들어 올리기만 한 경우”가 아니라, **plate에 내려놓고 gripper를 놓은 뒤 위로 빠진 경우**다.

## 5. 제공된 성공 사례

아래 ZIP은 43개 성공 중 사용자가 별도로 제공한 대표 사례다. Task 4·5·7은 전체 벤치마크에서 성공 0회이므로 성공 ZIP이 없다.

| Task | 대표 ZIP | Episode | 성공 스텝 | 처리 스텝 |
|---:|---|---|---:|---:|
| 0 | `episode_019task00.zip` | `episode_019` | 36 | 37 |
| 1 | `episode_027task01.zip` | `episode_027` | 49 | 50 |
| 2 | `episode_047task02.zip` | `episode_047` | 66 | 67 |
| 3 | `episode_027task03.zip` | `episode_027` | 96 | 97 |
| 6 | `episode_041task06.zip` | `episode_041` | 43 | 44 |
| 8 | `episode_044task08.zip` | `episode_044` | 87 | 88 |
| 9 | `episode_005task09.zip` | `episode_005` | 125 | 126 |

각 성공 ZIP에는 일반적으로 다음 자료가 포함되어 있다.

```text
episode.log
episode_result.json
raw_rgb.mp4
openvla_rgb.mp4
depth_preview.mp4
raw_rgb_first.png
raw_rgb_last.png
openvla_rgb_first.png
openvla_rgb_last.png
depth_preview_first.png
depth_preview_last.png
```

## 6. 관찰된 Task별 경향

사용자가 영상을 보고 관찰한 “카메라에서 멀리 있는 타겟일수록 실패율이 높고, 다른 물체 위에 있는 타겟도 어렵다”는 해석은 결과와 대체로 일치한다. 다만 현재 자료만으로 카메라 거리 하나만이 원인이라고 단정할 수는 없다.

### 6.1 멀리 있거나 높이 차이가 큰 타겟

- Task 4: top drawer, 성공 0%, 평균 적용 스텝 19.4
- Task 7: stove 위, 성공 0%, 평균 XY 오차 0.336 m, 평균 vertical gap 0.132 m
- Task 9: wooden cabinet 위, 성공 4%, 평균 XY 오차 0.465 m, 평균 vertical gap 0.193 m

대표 실패 결과에서도 Task 4의 bowl 중심은 대략 `[0.098, -0.117, 1.091]`이고 plate 중심은 `[0.055, 0.210, 0.907]`로 기록된다. 즉 목표 bowl이 plate와 상당히 다른 위치·높이에 있어, 긴 이동과 높은 target pose가 필요하다.

### 6.2 다른 물체 위에 있는 타겟

- Task 5: ramekin 위, 성공 0%, IK 실패가 50개 중 47개
- Task 3: cookie box 위, 성공 10%
- Task 7: stove 위, 성공 0%

이 경우에는 단순 XY 이동 외에 높은 Z 위치에서의 grasp, 지지물과의 겹침·가림, bowl을 들어 올린 뒤 plate로 내려놓는 높이 변화가 동시에 필요하다.

### 6.3 상대적으로 쉬운 타겟

Task 6은 cookie box 옆의 bowl을 대상으로 성공률 44%이고 평균 적용 스텝도 35.4로 가장 짧다. 이는 현재 파이프라인이 모든 Task에서 동일하게 실패하는 것은 아니며, **타겟이 충분히 접근 가능하고 plate로 이동하는 경로가 단순한 경우에는 동작이 성립한다**는 것을 보여준다.

## 7. 현재 파이프라인

```mermaid
flowchart TD
    A[LIBERO task + pose JSON] --> B[Isaac Sim scene and agentview RGB]
    B --> C[OpenVLA server: square center crop and 224x224 preprocessing]
    C --> D[7D action: canonicalization and Lula IK / finger command]
    D --> E[Franka execution, placement evaluator, RGB/depth/video artifacts]
```

### 에피소드 제어 상태

```mermaid
stateDiagram-v2
    [*] --> Reset
    Reset --> Observe
    Observe --> ServerInference
    ServerInference --> CanonicalizeAction
    CanonicalizeAction --> LulaIK
    LulaIK --> Execute
    Execute --> EvaluatePlacement
    EvaluatePlacement --> Success: plate 안착 + release + 4cm clear
    EvaluatePlacement --> Observe: 계속 수행
    LulaIK --> Failure: IK 실패 및 stop 정책
    Success --> [*]
    Failure --> [*]
```

### 파일별 역할

| 파일/구성요소 | 역할 |
|---|---|
| `libero_spatial_environment.yaml` | Isaac Sim 장면, Franka reset pose, asset 경로, 카메라, Task별 object anchor와 평가 설정 |
| `libero_spatial_env_isaac601.py` | Isaac Sim stage 생성, fixed/dynamic asset 배치, 카메라 프레임, physics/material 설정, Task pose 적용, 최종 pose와 placement metric 계산 |
| `run_openvla_isaac_bridge.py` | 관측 획득, server 요청, 7D action 정규화, Lula IK 실행, gripper 명령, capture, 결과 JSON 생성 |
| `adapters/isaac_adapter.py` | canonical action과 Isaac world pose를 연결하고 arm target을 IK 기반 articulation 명령으로 적용 |
| `openvla_server.py` | OpenVLA processor/model 로딩, HTTP `/health`·`/predict`, server-side image preprocessing |
| `${LIBERO_ROOT}/libero_spatial_task_poses.json` | Task별 LIBERO `init_state_id=0` object/EEF pose 원본 |
| `benchmark_report.json` | 500개 에피소드의 집계 결과 |
| `summary.json` | 에피소드별 category, 종료 사유, 오차, 스텝 수와 집계 정보 |
| `benchmark_task0_9_50_direct_close.log` | Task 0–9 배치 실행 명령과 에피소드별 완료 기록 |

### 에피소드 자료 계보

```mermaid
flowchart TD
    A[Task 0–9] --> B[Episode]
    B --> C[raw_rgb.mp4]
    B --> D[openvla_rgb.mp4]
    B --> E[depth_preview.mp4]
    B --> F[episode.log]
    B --> G[episode_result.json]
```

## 8. 관측·카메라·서버 계약

### Isaac Sim 카메라

| 항목 | 실제 설정 |
|---|---|
| profile | `libero_agentview` |
| prim | `/World/agentview` |
| position | `[0.658613, 0.0, 1.610350]` m |
| orientation | `[0.638018, 0.304850, 0.304850, 0.638018]` wxyz |
| resolution | `640×480` |
| FOV | `87°×58°` |
| `flip_horizontal` | `true` |
| `rotate_180` | `false` |
| table calibration | `already_aligned`, delta 약 `[0, 0, 0]` |

`flip_horizontal=true`는 카메라의 물리적 위치나 자세를 뒤집는 것이 아니라, Isaac RTX agentview의 좌우 영상 convention을 LIBERO RGB convention에 맞추는 **이미지 단계 보정**이다. 현재 로그에도 `camera_orientation_changed=False`, `image_rotation_injected=False`로 기록되어 있다.

### RGB와 Depth의 사용 범위

- OpenVLA 서버로 전송되는 입력은 RGB다.
- Depth는 `depth_preview.mp4`와 프레임 진단을 위해 기록된다.
- 현재 benchmark의 OpenVLA 추론 경로에는 depth 기반 3D target 보정이 들어 있지 않다.
- 따라서 먼 타겟의 실제 깊이 또는 가려진 지지 관계를 모델이 RGB만으로 추론해야 한다.

### 서버의 실제 설정

서버 health/startup 로그에서 확인된 유효 설정은 다음과 같다.

| 항목 | 값 |
|---|---|
| 실행 파일 | `openvla_server.py` |
| model | `openvla/openvla-7b-finetuned-libero-spatial` |
| unnormalization key | `libero_spatial` |
| device / dtype | `cuda` / `bfloat16` |
| address | `127.0.0.1:8000` |
| center crop | `true` |
| square crop | `true` |
| **실제 crop area** | **0.35** |
| output image | `224×224` |
| linear zoom | `1.6903085` |
| preprocess owner | `server_only` |
| processed RGB 반환 | `true` |

### Crop 설정 주의사항

배치 summary의 `server_center_crop_area` 필드는 `0.55`로 기록되어 있지만, 배치 실행 시작 시 health 응답과 실제 server startup/process는 모두 `crop_area=0.35`를 보고했다.

따라서:

- `0.55`는 현재 benchmark summary에 남은 설정 메타데이터다.
- 실제 OpenVLA 입력에 적용된 crop은 **0.35**다.
- 현재 결과를 재현하거나 비교할 때는 실제 server health/startup 값인 `0.35`를 기준으로 해야 한다.
- 향후 benchmark 코드에서는 요청값과 유효 server값을 별도 필드로 기록하는 것이 바람직하다.

## 9. 제어 경로의 투명성

현재 runner는 일반적인 arm 이동을 Lula IK로 처리한다.

- OpenVLA 7D action → canonical action
- LIBERO world frame → Isaac world frame
- translation scale: `0.05 m`
- rotation scale: `0.5 rad`
- Lula `ArticulationKinematicsSolver` → Franka 7개 arm joint
- Isaac articulation action으로 arm command 적용

다만 다음의 직접 joint 경로는 존재한다.

1. 시작 시 설정된 Franka 초기 joint pose 적용
2. 시작 시 gripper open 상태 확립
3. IK 실패 시 설정에 따라 현재 pose hold/recovery
4. OpenVLA가 close transition을 출력할 때의 별도 finger close 명령

또한 기본 `close_approach_settle_steps=60`이 활성화되어 있다. close 신호가 들어오면 runner는:

1. 우선 arm을 OpenVLA가 출력한 target pose로 Lula IK를 통해 접근
2. 접근 중에는 gripper를 열어 둠
3. target pose가 위치·회전 허용 오차에 들어오면
4. 그때 finger-only close 명령을 적용

이 기능은 bowl 좌표를 코드에 넣어 teleport하거나 강제로 성공시키는 기능이 아니다. 하지만 **순수한 한 번의 OpenVLA 7D action을 그대로 즉시 적용하는 경로도 아니며**, close timing을 보정하는 일반적인 controller augmentation이다. 이 설정을 제거한 결과와 비교하려면 `close_approach_settle_steps` 및 close failure policy를 명시적으로 고정해야 한다.

현재 success evaluator 자체는 bowl 좌표를 덮어쓰거나 성공 플래그를 강제로 설정하지 않는다. 실제 object pose, support, footprint, gripper release/clearance를 읽어 판정한다.

## 10. 물리·접촉 관련 상태

로그에서 gripper 접촉 재질은 다음과 같이 설정되었다.

```text
static_friction=5.000
dynamic_friction=5.000
restitution=0.000
```

다만 다음 경고가 반복된다.

```text
native_collision_prims=0
no child collision prims were exposed under these finger links;
inherited fallback bindings=...
```

즉, 마찰 계수 값 자체는 5.0/5.0으로 적용되었지만, Franka finger link 아래의 native collision prim이 노출되지 않아 fallback binding이 사용되었다. 따라서 grasp 접촉의 물리적 fidelity는 아직 별도 검증이 필요하다.

그 외 stove/cabinet asset에서 invalid inertia 및 negative mass 관련 PhysX 경고도 있었다. 이번 결과는 런타임 오류 0회로 완료되었지만, elevated/support Task의 물리 결과를 해석할 때 이 경고를 제한사항으로 기록해야 한다.

## 11. 재현에 사용된 핵심 명령

### OpenVLA 서버

```bash
cd ${ISAACSIM_ROOT}/IsaacSimplerEnv/openvla_isaac_bridge
conda activate openvla

mkdir -p ${LIBERO_ROOT}/experiments/logs
set -o pipefail

python openvla_server.py \
  --model openvla/openvla-7b-finetuned-libero-spatial \
  --unnorm-key libero_spatial \
  --host 127.0.0.1 \
  --port 8000 \
  --device cuda \
  --dtype bfloat16 \
  --center-crop \
  --square-crop \
  --center-crop-area 0.35 \
  2>&1 | tee \
  ${LIBERO_ROOT}/experiments/logs/openvla_server_same_run_20260826.log

echo "server_exit_code=${PIPESTATUS[0]}"
```

### 단일 Isaac Sim 에피소드의 핵심 형태

```bash
${ISAACSIM_ROOT}/python.sh \
  ${ISAACSIM_ROOT}/IsaacSimplerEnv/openvla_isaac_bridge/run_openvla_isaac_bridge.py \
  --env-script ${ISAACSIM_ROOT}/IsaacSimplerEnv/openvla_isaac_bridge/libero_spatial_env_isaac601.py \
  --config ${ISAACSIM_ROOT}/IsaacSimplerEnv/openvla_isaac_bridge/libero_spatial_environment.yaml \
  --task-id 0 \
  --seed 7 \
  --server-url http://127.0.0.1:8000 \
  --steps 220 \
  --capture-dir ${LIBERO_ROOT}/experiments/benchmark_task0_9_50_direct_close/task_00/running/episode_000 \
  --episode-id episode_000 \
  --capture-every-n-steps 1 \
  --pose-json-path ${LIBERO_ROOT}/libero_spatial_task_poses.json \
  --no-cv-display \
  --sim-steps-per-action 10 \
  --task-success-confirmation-samples 3 \
  --task-success-confirmation-physics-steps 10 \
  2>&1 | tee \
  ${LIBERO_ROOT}/experiments/logs/task0_reproduction.log

echo "runner_exit_code=${PIPESTATUS[0]}"
```

배치 benchmark는 위 형태의 runner를 Task 0–9에 대해 각각 50회 실행하고, 결과를 다음 위치에 저장했다.

```text
${LIBERO_ROOT}/experiments/benchmark_task0_9_50_direct_close
```

## 12. 재현성 및 해석상의 제한

1. 모든 에피소드가 seed 7이므로, 여러 초기 상태 seed에 대한 일반화 성능은 아직 평가하지 않았다.
2. benchmark summary의 crop metadata `0.55`와 실제 server crop `0.35`가 다르다. 이 값을 수정하지 않으면 향후 실험 비교가 혼동될 수 있다.
3. depth 영상은 저장되지만 OpenVLA 추론 입력은 RGB이므로, 이번 실험은 depth 기반 3D 인식 실험이 아니다.
4. 성공 ZIP은 성공 43개 전체가 아니라 대표 사례 7개다.
5. 현재 로그에는 OpenVLA processor/model이 기록되지만, 별도의 DINOv2 detector나 별도 SigLIP–DINOv2 scene-graph 모듈이 독립적으로 실행되었다는 증거는 없다. OpenVLA 내부 vision encoder와 외부 인식 모듈을 구분해 기록해야 한다.
6. `return_code=0`인 배치 행도 내부 `task_success=false`일 수 있다. 프로세스가 정상 종료했다는 뜻과 Task 성공은 별도 필드로 해석해야 한다.

## 13. 우선순위가 높은 다음 검증

현재 결과에서 가장 먼저 분리해서 검증해야 할 항목은 다음과 같다.

1. **IK 실패 경로**: `ik_failure_policy=stop`과 `hold/observe`를 진단용으로 비교해, 정책 target 자체가 unreachable인지 controller stop이 결과를 악화시키는지 분리한다.
2. **거리·높이별 Task군**: Task 4·7·9와 Task 6을 대상으로 camera pose는 유지한 채 target pose와 IK 성공률을 비교한다.
3. **RGB-only 대 depth-assisted ablation**: depth를 단순히 화면에 표시하는 것과 실제 target pose 보정에 사용하는 것을 분리한다.
4. **close approach ablation**: 기본 60 physics steps와 close approach 비활성 조건을 같은 seed·같은 server crop으로 비교한다.
5. **finger collision geometry 검증**: friction 5.0/5.0을 유지하되 native collision prim이 실제로 finger geometry에 바인딩되는지 확인한다.
6. **crop metadata 정리**: benchmark 기록의 `server_center_crop_area`를 실제 health 응답값과 일치시키거나 `requested_crop_area`와 `effective_crop_area`로 분리한다.

## 14. 근거 자료

주요 집계와 설정 확인에 사용한 자료는 다음과 같다.

```text
benchmark_report.json
benchmark_report(2).md
summary.json
benchmark_task0_9_50_direct_close.log

episode_result00-1.json ... episode_result09-2.json
episode00-1.log ... episode09-2.log

episode_019task00.zip
episode_027task01.zip
episode_047task02.zip
episode_027task03.zip
episode_041task06.zip
episode_044task08.zip
episode_005task09.zip

openvla_server_libero_zoom_crop.log
openvla_server_libero_zoom_crop(1).log
openvla_server_same_run_20260826.log
openvla_health_same_benchmark.json
openvla_health_same_benchmark_check.json

libero_spatial_environment(20260825-021552).yaml
libero_spatial_env_isaac601(20260825-021553).py
run_openvla_isaac_bridge.py
```

---

### 요약

현재 시스템은 서버·카메라·캡처 자체는 정상적으로 동작하고 있으며, 성공 판정도 bowl을 plate에 놓고 gripper를 release한 뒤 clear하는 조건으로 비교적 엄격하게 수행된다. 낮은 전체 성공률의 핵심 후보는 **먼 거리·높은 위치·다른 물체 위의 타겟에서 발생하는 RGB-only 공간 판단 오차와 그에 따른 Lula IK 실패/조기 정지**다. 다음 실험에서는 crop 값, close approach, IK stop 정책, depth 활용 여부를 한 번에 섞지 말고 각각 독립적으로 비교해야 한다.
