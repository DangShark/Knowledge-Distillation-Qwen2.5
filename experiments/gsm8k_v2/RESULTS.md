>> python -m kd.compare instruct_test_0shot.jsonl sft_1sol_test_0shot.jsonl sft_4sol_test_0shot.jsonl kd_offline_test_0shot.jsonl kd_onpolicy_test_0shot.jsonl --names instruct sft_1sol sft_4sol kd_offline kd_onpolicy --metric strict
n = 1319 questions, metric = strict

| run | accuracy | 95% CI | diff vs baseline | 95% CI of diff | McNemar p | new wins / base wins |
|---|---|---|---|---|---|---|
| instruct | 40.2 | [37.6, 42.9] | - | - | - | - |
| sft_1sol | 52.1 | [49.4, 54.8] | +11.9 | [+9.0, +14.8] | 1.8e-15 | 276 / 119 |
| sft_4sol | 55.0 | [52.3, 57.7] | +14.9 | [+12.0, +17.7] | 1.7e-23 | 297 / 101 |
| kd_offline | 55.0 | [52.3, 57.7] | +14.9 | [+12.0, +17.7] | 1.3e-23 | 296 / 100 |
| kd_onpolicy | 57.6 | [54.9, 60.3] | +17.4 | [+14.6, +20.2] | 5.4e-31 | 322 / 92 |
>> python -m kd.compare instruct_test_0shot.jsonl sft_1sol_test_0shot.jsonl sft_4sol_test_0shot.jsonl kd_offline_test_0shot.jsonl kd_onpolicy_test_0shot.jsonl --names instruct sft_1sol sft_4sol kd_offline kd_onpolicy --metric lenient
n = 1319 questions, metric = lenient

| run | accuracy | 95% CI | diff vs baseline | 95% CI of diff | McNemar p | new wins / base wins |
|---|---|---|---|---|---|---|
| instruct | 48.1 | [45.4, 50.8] | - | - | - | - |
| sft_1sol | 52.1 | [49.4, 54.8] | +4.0 | [+1.4, +6.7] | 0.004 | 190 / 137 |
| sft_4sol | 55.1 | [52.4, 57.8] | +7.1 | [+4.3, +9.7] | 5e-07 | 216 / 123 |
| kd_offline | 55.2 | [52.5, 57.9] | +7.1 | [+4.4, +9.8] | 3e-07 | 214 / 120 |
| kd_onpolicy | 57.8 | [55.1, 60.4] | +9.7 | [+7.0, +12.4] | 3.7e-12 | 235 / 107 |
>> python -m kd.compare instruct_test_0shot.jsonl sft_1sol_test_0shot.jsonl --names instruct sft_1sol
n = 1319 questions, metric = strict

| run | accuracy | 95% CI | diff vs baseline | 95% CI of diff | McNemar p | new wins / base wins |
|---|---|---|---|---|---|---|
| instruct | 40.2 | [37.6, 42.9] | - | - | - | - |
| sft_1sol | 52.1 | [49.4, 54.8] | +11.9 | [+9.0, +14.8] | 1.8e-15 | 276 / 119 |
>> python -m kd.compare sft_1sol_test_0shot.jsonl sft_4sol_test_0shot.jsonl --names sft_1sol sft_4sol
n = 1319 questions, metric = strict

| run | accuracy | 95% CI | diff vs baseline | 95% CI of diff | McNemar p | new wins / base wins |
|---|---|---|---|---|---|---|
| sft_1sol | 52.1 | [49.4, 54.8] | - | - | - | - |
| sft_4sol | 55.0 | [52.3, 57.7] | +3.0 | [+0.5, +5.5] | 0.023 | 160 / 121 |
>> python -m kd.compare sft_4sol_test_0shot.jsonl kd_offline_test_0shot.jsonl --names sft_4sol kd_offline
n = 1319 questions, metric = strict

| run | accuracy | 95% CI | diff vs baseline | 95% CI of diff | McNemar p | new wins / base wins |
|---|---|---|---|---|---|---|
| sft_4sol | 55.0 | [52.3, 57.7] | - | - | - | - |
| kd_offline | 55.0 | [52.3, 57.7] | +0.0 | [-2.4, +2.4] | 1 | 128 / 128 |
>> python -m kd.compare sft_4sol_test_0shot.jsonl kd_onpolicy_test_0shot.jsonl --names sft_4sol kd_onpolicy
n = 1319 questions, metric = strict

| run | accuracy | 95% CI | diff vs baseline | 95% CI of diff | McNemar p | new wins / base wins |
|---|---|---|---|---|---|---|
| sft_4sol | 55.0 | [52.3, 57.7] | - | - | - | - |
| kd_onpolicy | 57.6 | [54.9, 60.3] | +2.6 | [+0.1, +5.1] | 0.046 | 154 / 120 |
>> python -m kd.compare kd_offline_test_0shot.jsonl kd_onpolicy_test_0shot.jsonl --names kd_offline kd_onpolicy
n = 1319 questions, metric = strict

| run | accuracy | 95% CI | diff vs baseline | 95% CI of diff | McNemar p | new wins / base wins |
|---|---|---|---|---|---|---|
| kd_offline | 55.0 | [52.3, 57.7] | - | - | - | - |
| kd_onpolicy | 57.6 | [54.9, 60.3] | +2.6 | [+0.2, +4.9] | 0.034 | 139 / 105 |
>> python -m kd.compare instruct_test_4shot.jsonl kd_onpolicy_test_0shot.jsonl --names instruct_4shot kd_onpolicy
n = 1319 questions, metric = strict

| run | accuracy | 95% CI | diff vs baseline | 95% CI of diff | McNemar p | new wins / base wins |
|---|---|---|---|---|---|---|
| instruct_4shot | 38.9 | [36.3, 41.6] | - | - | - | - |
| kd_onpolicy | 57.6 | [54.9, 60.3] | +18.7 | [+15.8, +21.7] | 1.2e-34 | 337 / 90 |
>> python -m kd.compare instruct_test_0shot.jsonl sft_4sol_s43_test_0shot.jsonl kd_onpolicy_s43_test_0shot.jsonl
n = 1319 questions, metric = strict

| run | accuracy | 95% CI | diff vs baseline | 95% CI of diff | McNemar p | new wins / base wins |
|---|---|---|---|---|---|---|
| instruct_test_0shot.jsonl | 40.2 | [37.6, 42.9] | - | - | - | - |
| sft_4sol_s43_test_0shot.jsonl | 55.2 | [52.5, 57.9] | +15.0 | [+12.1, +17.8] | 7.7e-24 | 299 / 101 |
| kd_onpolicy_s43_test_0shot.jsonl | 55.0 | [52.3, 57.6] | +14.8 | [+11.8, +17.7] | 7.3e-22 | 309 / 114 |
