# M002 frozen configuration

Recorded before M002 test preparation or scoring on 2026-09-27.

- Cross-encoder: `artifacts/model_A0/model.safetensors`
  - SHA-256: `c230f409910b86af846641e32c5f24947507313c779c55c3bb71bd90d06011f8`
- Cross-encoder config SHA-256: `605adb015f487666e52a281158001c26fd3115bad0f7e51b4d829b39de1d11a7`
- Fusion model: `artifacts/lgbm_fusion_A1a.txt`
  - SHA-256: `e71c0668069214a83b9eac825ffc09fa2fe29476ee61c209545d8529d86d9ddd`
- Decoder: one owner, `tau=0.50`, `delta=0.40`
- Candidate scope for cross-encoder: top 5 M001 LightGBM candidates per S1
- Maximum sequence length: 128

Frozen validation:

- A1b tuning CSV SHA-256: `2220f6274702bba8116e00984ebc7ea5ef46f876679167cd891d28c24d8d6f84`
- HoldoutB result CSV SHA-256: `1528b3319044ac2426ef36478d761c630b681e7b10e4755351b9d1cbbef7ce57`
- HoldoutB macro F0.5: `0.98568005456659`

Test outputs and country diagnostics are reporting-only. They must not alter any configuration above.
