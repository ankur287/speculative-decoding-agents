# Results summary

Generated 2026-11-26T16:06:51.448+00:00 from 29854 request records in `results/raw`.
Every number below was computed from the measured logs. The file it came from is in brackets.
Machine: Apple M5 Pro 48GB

## Greedy output match vs BASE

- Totals: 19041 match, 1349 mismatch, 0 prompt mismatch, 0 without baseline [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W1/DRAFT-16: 126 of 240 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W1/DRAFT-2: 129 of 240 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W1/DRAFT-4: 129 of 240 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W1/DRAFT-8: 129 of 240 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W2/DRAFT-16: 45 of 492 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W2/DRAFT-2: 45 of 492 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W2/DRAFT-4: 45 of 492 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W2/DRAFT-8: 45 of 492 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W5/DRAFT-16: 48 of 624 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W5/DRAFT-2: 48 of 624 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W5/DRAFT-4: 48 of 624 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W5/DRAFT-4+NGRAM-mod: 46 of 624 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W5/DRAFT-8: 48 of 624 [`results/tables/verify_summary.json`]
- MISMATCH A/llamacpp/W5/NGRAM-mod: 8 of 624 [`results/tables/verify_summary.json`]
- MISMATCH A/mlx/W1/MLX-DRAFT-4: 128 of 160 [`results/tables/verify_summary.json`]
- MISMATCH A/mlx/W2/MLX-DRAFT-4: 46 of 328 [`results/tables/verify_summary.json`]
- MISMATCH A/mlx/W3/MLX-DRAFT-4: 4 of 400 [`results/tables/verify_summary.json`]
- MISMATCH A/mlx/W4/MLX-DRAFT-4: 22 of 300 [`results/tables/verify_summary.json`]
- MISMATCH C/llamacpp/W1/DRAFT-4: 88 of 160 [`results/tables/verify_summary.json`]
- MISMATCH C/llamacpp/W2/DRAFT-4: 78 of 328 [`results/tables/verify_summary.json`]
- MISMATCH C/llamacpp/W3/DRAFT-4: 8 of 400 [`results/tables/verify_summary.json`]
- MISMATCH C/llamacpp/W5/DRAFT-4: 36 of 384 [`results/tables/verify_summary.json`]

## Acceptance by workload at k=4 (RQ1, temperature 0)

- pair A W1: 0.541 (95% CI 0.502-0.580, pooled 0.493, n=80 prompts) [`results/tables/acceptance.csv`]
- pair A W2: 0.884 (95% CI 0.873-0.895, pooled 0.876, n=164 prompts) [`results/tables/acceptance.csv`]
- pair A W3: 0.920 (95% CI 0.910-0.929, pooled 0.918, n=200 prompts) [`results/tables/acceptance.csv`]
- pair A W4: 0.953 (95% CI 0.946-0.960, pooled 0.952, n=150 prompts) [`results/tables/acceptance.csv`]
- pair A W5: 0.718 (95% CI 0.692-0.744, pooled 0.659, n=208 prompts) [`results/tables/acceptance.csv`]
- pair C W1: 0.672 (95% CI 0.640-0.705, pooled 0.666, n=80 prompts) [`results/tables/acceptance.csv`]
- pair C W2: 0.843 (95% CI 0.834-0.853, pooled 0.845, n=164 prompts) [`results/tables/acceptance.csv`]
- pair C W3: 0.840 (95% CI 0.826-0.853, pooled 0.832, n=200 prompts) [`results/tables/acceptance.csv`]
- pair C W4: 0.926 (95% CI 0.916-0.936, pooled 0.927, n=150 prompts) [`results/tables/acceptance.csv`]
- pair C W5: 0.665 (95% CI 0.643-0.688, pooled 0.642, n=192 prompts) [`results/tables/acceptance.csv`]

## End-to-end speedup vs baseline (RQ2/RQ3)

- pair A llamacpp T=0.0 W1 DRAFT-2: 1.115x (95% CI 1.080-1.154, n=80, acceptance 0.639) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W1 DRAFT-4: 1.187x (95% CI 1.131-1.249, n=80, acceptance 0.493) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W1 DRAFT-8: 0.854x (95% CI 0.795-0.921, n=80, acceptance 0.321) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W1 DRAFT-16: 0.448x (95% CI 0.410-0.492, n=80, acceptance 0.181) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W2 DRAFT-2: 1.359x (95% CI 1.346-1.369, n=164, acceptance 0.927) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W2 DRAFT-4: 1.716x (95% CI 1.690-1.738, n=164, acceptance 0.876) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W2 DRAFT-8: 1.658x (95% CI 1.615-1.698, n=164, acceptance 0.786) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W2 DRAFT-16: 1.249x (95% CI 1.192-1.303, n=164, acceptance 0.644) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W3 DRAFT-2: 1.205x (95% CI 1.197-1.212, n=200, acceptance 0.948) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W3 DRAFT-4: 1.406x (95% CI 1.391-1.421, n=200, acceptance 0.918) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W3 DRAFT-8: 1.415x (95% CI 1.396-1.433, n=200, acceptance 0.845) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W3 DRAFT-16: 1.221x (95% CI 1.197-1.242, n=200, acceptance 0.733) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W3 DRAFT-4+NGRAM-mod: 1.413x (95% CI 1.395-1.433, n=200, acceptance 0.912) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W3 NGRAM-mod: 1.001x (95% CI 0.996-1.011, n=200, acceptance 0.598) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W3 NGRAM-simple: 0.994x (95% CI 0.989-1.000, n=200, acceptance 0.066) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W4 DRAFT-2: 1.332x (95% CI 1.328-1.335, n=150, acceptance 0.980) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W4 DRAFT-4: 1.653x (95% CI 1.644-1.663, n=150, acceptance 0.952) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W4 DRAFT-8: 1.680x (95% CI 1.668-1.693, n=150, acceptance 0.900) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W4 DRAFT-16: 1.460x (95% CI 1.437-1.483, n=150, acceptance 0.835) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W4 DRAFT-4+NGRAM-mod: 1.647x (95% CI 1.635-1.658, n=150, acceptance 0.876) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W4 NGRAM-mod: 0.996x (95% CI 0.995-0.998, n=150, acceptance 0.085) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W4 NGRAM-simple: 0.996x (95% CI 0.993-0.999, n=150, acceptance 0.083) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W5 DRAFT-2: 0.925x (95% CI 0.919-0.931, n=208, acceptance 0.794) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W5 DRAFT-4: 0.940x (95% CI 0.932-0.948, n=208, acceptance 0.659) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W5 DRAFT-8: 0.911x (95% CI 0.899-0.923, n=208, acceptance 0.495) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W5 DRAFT-16: 0.789x (95% CI 0.768-0.811, n=208, acceptance 0.312) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W5 DRAFT-4+NGRAM-mod: 0.954x (95% CI 0.942-0.968, n=208, acceptance 0.508) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W5 NGRAM-mod: 1.030x (95% CI 1.019-1.042, n=208, acceptance 0.304) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.0 W5 NGRAM-simple: 1.003x (95% CI 1.000-1.007, n=208, acceptance 0.140) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.7 W1 DRAFT-4: 1.150x (95% CI 1.102-1.201, n=80, acceptance 0.469) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.7 W1 DRAFT-8: 0.816x (95% CI 0.768-0.871, n=80, acceptance 0.300) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.7 W2 DRAFT-4: 1.722x (95% CI 1.701-1.744, n=164, acceptance 0.872) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.7 W2 DRAFT-8: 1.658x (95% CI 1.620-1.694, n=164, acceptance 0.780) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.7 W3 DRAFT-4: 1.415x (95% CI 1.400-1.429, n=200, acceptance 0.915) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.7 W3 DRAFT-8: 1.416x (95% CI 1.397-1.433, n=200, acceptance 0.842) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.7 W4 DRAFT-4: 1.663x (95% CI 1.654-1.673, n=150, acceptance 0.953) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.7 W4 DRAFT-8: 1.687x (95% CI 1.674-1.701, n=150, acceptance 0.901) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.7 W5 DRAFT-4: 0.934x (95% CI 0.927-0.942, n=208, acceptance 0.630) [`results/tables/speedup.csv`]
- pair A llamacpp T=0.7 W5 DRAFT-8: 0.904x (95% CI 0.891-0.916, n=208, acceptance 0.465) [`results/tables/speedup.csv`]
- pair A mlx T=0.0 W1 MLX-DRAFT-4: 1.378x (95% CI 1.315-1.442, n=80, acceptance n/a) [`results/tables/speedup.csv`]
- pair A mlx T=0.0 W2 MLX-DRAFT-4: 1.956x (95% CI 1.925-1.986, n=164, acceptance n/a) [`results/tables/speedup.csv`]
- pair A mlx T=0.0 W3 MLX-DRAFT-4: 1.564x (95% CI 1.542-1.587, n=200, acceptance n/a) [`results/tables/speedup.csv`]
- pair A mlx T=0.0 W4 MLX-DRAFT-4: 1.867x (95% CI 1.847-1.888, n=150, acceptance n/a) [`results/tables/speedup.csv`]
- pair C llamacpp T=0.0 W1 DRAFT-4: 1.197x (95% CI 1.158-1.237, n=80, acceptance 0.666) [`results/tables/speedup.csv`]
- pair C llamacpp T=0.0 W2 DRAFT-4: 1.418x (95% CI 1.400-1.438, n=164, acceptance 0.845) [`results/tables/speedup.csv`]
- pair C llamacpp T=0.0 W3 DRAFT-4: 1.169x (95% CI 1.156-1.182, n=200, acceptance 0.832) [`results/tables/speedup.csv`]
- pair C llamacpp T=0.0 W4 DRAFT-4: 1.401x (95% CI 1.390-1.412, n=150, acceptance 0.927) [`results/tables/speedup.csv`]
- pair C llamacpp T=0.0 W5 DRAFT-4: 0.902x (95% CI 0.896-0.910, n=192, acceptance 0.642) [`results/tables/speedup.csv`]

## Break-even acceptance (rule of thumb)

- pair A, all speculative configs: break-even acceptance 0.430 (95% CI 0.422-0.437, linear fit, slope 0.802, R² 0.424, n=11978; within [0,1]) [`results/tables/break_even.json`]
  - k=2: 0.637 (95% CI 0.616-0.655, n=2406) [`results/tables/break_even.json`]
  - k=4: 0.489 (95% CI 0.473-0.504, n=2406) [`results/tables/break_even.json`]
  - k=8: 0.456 (95% CI 0.449-0.464, n=2406) [`results/tables/break_even.json`]
  - k=16: 0.533 (95% CI 0.529-0.537, n=2406) [`results/tables/break_even.json`]
- pair C, all speculative configs: break-even acceptance 0.597 (95% CI 0.586-0.608, linear fit, slope 1.027, R² 0.466, n=1572; within [0,1]) [`results/tables/break_even.json`]
  - k=4: 0.597 (95% CI 0.586-0.608, n=1572) [`results/tables/break_even.json`]

## Best draft lengths (by geometric-mean speedup across workloads)

- pair A: k=4, k=8 [`results/tables/speedup.csv`]
- pair C: k=4 [`results/tables/speedup.csv`]

## Where the time goes: prefill vs decode

- pair A llamacpp T=0.0 W1 BASE: prefill share 0.017, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=80 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W1 DRAFT-16: prefill share 0.008, decode speedup 0.444x, end-to-end 0.448x (Amdahl prediction 0.448x), n=80 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W1 DRAFT-2: prefill share 0.019, decode speedup 1.118x, end-to-end 1.115x (Amdahl prediction 1.116x), n=80 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W1 DRAFT-4: prefill share 0.021, decode speedup 1.192x, end-to-end 1.187x (Amdahl prediction 1.188x), n=80 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W1 DRAFT-8: prefill share 0.015, decode speedup 0.852x, end-to-end 0.854x (Amdahl prediction 0.854x), n=80 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W2 BASE: prefill share 0.042, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=164 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W2 DRAFT-16: prefill share 0.053, decode speedup 1.266x, end-to-end 1.249x (Amdahl prediction 1.251x), n=164 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W2 DRAFT-2: prefill share 0.057, decode speedup 1.382x, end-to-end 1.359x (Amdahl prediction 1.360x), n=164 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W2 DRAFT-4: prefill share 0.072, decode speedup 1.774x, end-to-end 1.716x (Amdahl prediction 1.718x), n=164 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W2 DRAFT-8: prefill share 0.069, decode speedup 1.708x, end-to-end 1.658x (Amdahl prediction 1.660x), n=164 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W3 BASE: prefill share 0.299, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W3 DRAFT-16: prefill share 0.378, decode speedup 1.389x, end-to-end 1.221x (Amdahl prediction 1.232x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W3 DRAFT-2: prefill share 0.371, decode speedup 1.347x, end-to-end 1.205x (Amdahl prediction 1.208x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W3 DRAFT-4: prefill share 0.434, decode speedup 1.753x, end-to-end 1.406x (Amdahl prediction 1.415x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W3 DRAFT-4+NGRAM-mod: prefill share 0.437, decode speedup 1.769x, end-to-end 1.413x (Amdahl prediction 1.421x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W3 DRAFT-8: prefill share 0.428, decode speedup 1.740x, end-to-end 1.415x (Amdahl prediction 1.420x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W3 NGRAM-mod: prefill share 0.300, decode speedup 1.002x, end-to-end 1.001x (Amdahl prediction 1.001x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W3 NGRAM-simple: prefill share 0.297, decode speedup 0.992x, end-to-end 0.994x (Amdahl prediction 0.994x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W4 BASE: prefill share 0.141, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W4 DRAFT-16: prefill share 0.208, decode speedup 1.596x, end-to-end 1.460x (Amdahl prediction 1.471x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W4 DRAFT-2: prefill share 0.189, decode speedup 1.412x, end-to-end 1.332x (Amdahl prediction 1.334x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W4 DRAFT-4: prefill share 0.234, decode speedup 1.860x, end-to-end 1.653x (Amdahl prediction 1.657x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W4 DRAFT-4+NGRAM-mod: prefill share 0.234, decode speedup 1.851x, end-to-end 1.647x (Amdahl prediction 1.651x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W4 DRAFT-8: prefill share 0.235, decode speedup 1.892x, end-to-end 1.680x (Amdahl prediction 1.685x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W4 NGRAM-mod: prefill share 0.140, decode speedup 0.996x, end-to-end 0.996x (Amdahl prediction 0.996x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W4 NGRAM-simple: prefill share 0.140, decode speedup 0.995x, end-to-end 0.996x (Amdahl prediction 0.996x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W5 BASE: prefill share 0.774, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=208 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W5 DRAFT-16: prefill share 0.683, decode speedup 0.565x, end-to-end 0.789x (Amdahl prediction 0.792x), n=208 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W5 DRAFT-2: prefill share 0.804, decode speedup 1.071x, end-to-end 0.925x (Amdahl prediction 0.930x), n=208 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W5 DRAFT-4: prefill share 0.816, decode speedup 1.157x, end-to-end 0.940x (Amdahl prediction 0.944x), n=208 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W5 DRAFT-4+NGRAM-mod: prefill share 0.833, decode speedup 1.304x, end-to-end 0.954x (Amdahl prediction 0.963x), n=208 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W5 DRAFT-8: prefill share 0.779, decode speedup 0.941x, end-to-end 0.911x (Amdahl prediction 0.918x), n=208 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W5 NGRAM-mod: prefill share 0.799, decode speedup 1.157x, end-to-end 1.030x (Amdahl prediction 1.031x), n=208 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.0 W5 NGRAM-simple: prefill share 0.776, decode speedup 1.015x, end-to-end 1.003x (Amdahl prediction 1.003x), n=208 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W1 BASE: prefill share 0.017, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=80 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W1 DRAFT-4: prefill share 0.020, decode speedup 1.154x, end-to-end 1.150x (Amdahl prediction 1.150x), n=80 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W1 DRAFT-8: prefill share 0.014, decode speedup 0.813x, end-to-end 0.816x (Amdahl prediction 0.816x), n=80 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W2 BASE: prefill share 0.042, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=164 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W2 DRAFT-4: prefill share 0.072, decode speedup 1.782x, end-to-end 1.722x (Amdahl prediction 1.725x), n=164 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W2 DRAFT-8: prefill share 0.068, decode speedup 1.709x, end-to-end 1.658x (Amdahl prediction 1.661x), n=164 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W3 BASE: prefill share 0.297, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W3 DRAFT-4: prefill share 0.433, decode speedup 1.761x, end-to-end 1.415x (Amdahl prediction 1.420x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W3 DRAFT-8: prefill share 0.426, decode speedup 1.742x, end-to-end 1.416x (Amdahl prediction 1.422x), n=200 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W4 BASE: prefill share 0.139, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W4 DRAFT-4: prefill share 0.233, decode speedup 1.873x, end-to-end 1.663x (Amdahl prediction 1.668x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W4 DRAFT-8: prefill share 0.233, decode speedup 1.898x, end-to-end 1.687x (Amdahl prediction 1.692x), n=150 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W5 BASE: prefill share 0.774, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=208 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W5 DRAFT-4: prefill share 0.813, decode speedup 1.135x, end-to-end 0.934x (Amdahl prediction 0.941x), n=208 [`results/tables/time_split.csv`]
- pair A llamacpp T=0.7 W5 DRAFT-8: prefill share 0.773, decode speedup 0.905x, end-to-end 0.904x (Amdahl prediction 0.911x), n=208 [`results/tables/time_split.csv`]
- pair A mlx T=0.0 W1 MLX-BASE: prefill share 0.023, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=80 [`results/tables/time_split.csv`]
- pair A mlx T=0.0 W1 MLX-DRAFT-4: prefill share 0.039, decode speedup 1.400x, end-to-end 1.378x (Amdahl prediction 1.377x), n=80 [`results/tables/time_split.csv`]
- pair A mlx T=0.0 W2 MLX-BASE: prefill share 0.045, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=164 [`results/tables/time_split.csv`]
- pair A mlx T=0.0 W2 MLX-DRAFT-4: prefill share 0.108, decode speedup 2.095x, end-to-end 1.956x (Amdahl prediction 1.956x), n=164 [`results/tables/time_split.csv`]
- pair A mlx T=0.0 W3 MLX-BASE: prefill share 0.284, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=200 [`results/tables/time_split.csv`]
- pair A mlx T=0.0 W3 MLX-DRAFT-4: prefill share 0.530, decode speedup 2.370x, end-to-end 1.564x (Amdahl prediction 1.555x), n=200 [`results/tables/time_split.csv`]
- pair A mlx T=0.0 W4 MLX-BASE: prefill share 0.143, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=150 [`results/tables/time_split.csv`]
- pair A mlx T=0.0 W4 MLX-DRAFT-4: prefill share 0.320, decode speedup 2.348x, end-to-end 1.867x (Amdahl prediction 1.863x), n=150 [`results/tables/time_split.csv`]
- pair C llamacpp T=0.0 W1 BASE: prefill share 0.018, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=80 [`results/tables/time_split.csv`]
- pair C llamacpp T=0.0 W1 DRAFT-4: prefill share 0.022, decode speedup 1.202x, end-to-end 1.197x (Amdahl prediction 1.198x), n=80 [`results/tables/time_split.csv`]
- pair C llamacpp T=0.0 W2 BASE: prefill share 0.037, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=164 [`results/tables/time_split.csv`]
- pair C llamacpp T=0.0 W2 DRAFT-4: prefill share 0.052, decode speedup 1.443x, end-to-end 1.418x (Amdahl prediction 1.419x), n=164 [`results/tables/time_split.csv`]
- pair C llamacpp T=0.0 W3 BASE: prefill share 0.352, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=200 [`results/tables/time_split.csv`]
- pair C llamacpp T=0.0 W3 DRAFT-4: prefill share 0.432, decode speedup 1.337x, end-to-end 1.169x (Amdahl prediction 1.171x), n=200 [`results/tables/time_split.csv`]
- pair C llamacpp T=0.0 W4 BASE: prefill share 0.147, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=150 [`results/tables/time_split.csv`]
- pair C llamacpp T=0.0 W4 DRAFT-4: prefill share 0.207, decode speedup 1.511x, end-to-end 1.401x (Amdahl prediction 1.404x), n=150 [`results/tables/time_split.csv`]
- pair C llamacpp T=0.0 W5 BASE: prefill share 0.811, decode speedup 1.000x, end-to-end 1.000x (Amdahl prediction 1.000x), n=192 [`results/tables/time_split.csv`]
- pair C llamacpp T=0.0 W5 DRAFT-4: prefill share 0.841, decode speedup 1.071x, end-to-end 0.902x (Amdahl prediction 0.903x), n=192 [`results/tables/time_split.csv`]

## Whole agent episodes (W5)

- pair A llamacpp T=0.0 DRAFT-16: episode speedup 0.789x (95% CI 0.771-0.807, 22 episodes, 9.5 steps each, mean saved -10.91 s) [`results/tables/episodes.csv`]
- pair A llamacpp T=0.0 DRAFT-2: episode speedup 0.925x (95% CI 0.917-0.934, 22 episodes, 9.5 steps each, mean saved -3.30 s) [`results/tables/episodes.csv`]
- pair A llamacpp T=0.0 DRAFT-4: episode speedup 0.940x (95% CI 0.929-0.952, 22 episodes, 9.5 steps each, mean saved -2.61 s) [`results/tables/episodes.csv`]
- pair A llamacpp T=0.0 DRAFT-4+NGRAM-mod: episode speedup 0.954x (95% CI 0.941-0.967, 22 episodes, 9.5 steps each, mean saved -1.99 s) [`results/tables/episodes.csv`]
- pair A llamacpp T=0.0 DRAFT-8: episode speedup 0.911x (95% CI 0.898-0.924, 22 episodes, 9.5 steps each, mean saved -3.98 s) [`results/tables/episodes.csv`]
- pair A llamacpp T=0.0 NGRAM-mod: episode speedup 1.030x (95% CI 1.019-1.041, 22 episodes, 9.5 steps each, mean saved 1.19 s) [`results/tables/episodes.csv`]
- pair A llamacpp T=0.0 NGRAM-simple: episode speedup 1.003x (95% CI 0.999-1.008, 22 episodes, 9.5 steps each, mean saved 0.13 s) [`results/tables/episodes.csv`]
- pair A llamacpp T=0.7 DRAFT-4: episode speedup 0.934x (95% CI 0.926-0.945, 22 episodes, 9.5 steps each, mean saved -2.87 s) [`results/tables/episodes.csv`]
- pair A llamacpp T=0.7 DRAFT-8: episode speedup 0.904x (95% CI 0.892-0.917, 22 episodes, 9.5 steps each, mean saved -4.37 s) [`results/tables/episodes.csv`]
- pair C llamacpp T=0.0 DRAFT-4: episode speedup 0.902x (95% CI 0.896-0.910, 22 episodes, 8.7 steps each, mean saved -4.67 s) [`results/tables/episodes.csv`]

## Draft share by token class (MLX)

- pair A T=0.0 W1 MLX-BASE chat text: 0.000 of 52296 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W1 MLX-DRAFT-4 chat text: 0.644 of 51842 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W2 MLX-BASE code: 0.000 of 65514 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W2 MLX-DRAFT-4 code: 0.767 of 65562 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W3 MLX-BASE structure: 0.000 of 9110 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W3 MLX-BASE name: 0.000 of 1644 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W3 MLX-BASE value: 0.000 of 3030 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W3 MLX-BASE outside: 0.000 of 1942 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W3 MLX-DRAFT-4 structure: 0.786 of 9118 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W3 MLX-DRAFT-4 name: 0.875 of 1644 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W3 MLX-DRAFT-4 value: 0.783 of 3030 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W3 MLX-DRAFT-4 outside: 0.803 of 1944 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W4 MLX-BASE structure: 0.000 of 10766 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W4 MLX-BASE name: 0.000 of 338 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W4 MLX-BASE value: 0.000 of 9352 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W4 MLX-BASE outside: 0.000 of 1472 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W4 MLX-DRAFT-4 structure: 0.786 of 10696 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W4 MLX-DRAFT-4 name: 0.905 of 338 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W4 MLX-DRAFT-4 value: 0.797 of 9352 tokens from the draft [`results/tables/token_classes.csv`]
- pair A T=0.0 W4 MLX-DRAFT-4 outside: 0.763 of 1418 tokens from the draft [`results/tables/token_classes.csv`]

## Drift across repeats

- A/llamacpp/W1/DRAFT-4 T=0.7: relative spread 0.060 of per-repeat median tok/s {"0": 65.85162114595451, "1": 64.71401926846093, "2": 68.67802667764298} [`results/tables/drift.csv`]
- A/llamacpp/W1/DRAFT-8 T=0.7: relative spread 0.092 of per-repeat median tok/s {"0": 48.83998807562507, "1": 45.78955606232732, "2": 50.2677461079288} [`results/tables/drift.csv`]

<!-- cache_followup:start -->

## Follow-up: prompt cache on W5 (DRAFT-4 vs BASE, pair A)

phase6_cache replays W5 episode by episode with `cache_prompt: true` (2 repeats), so each step reuses the KV cache of the previous one. The uncached reference is phase2 (same steps, `cache_prompt: false`, 3 repeats). Records: [results/raw_cache] and [results/raw]. Tables: [results/tables/cache_followup.json].

Cache hit rate (share of prompt tokens served from the KV cache, cached run):

| Config | Steps | Requests | Mean prompt tokens | Mean tokens processed | Hit rate (pooled) | Hit rate (median step) |
|---|---|---|---|---|---|---|
| BASE | all steps | 416 | 4085 | 296 | 0.928 | 0.979 |
| BASE | first step | 44 | 3660 | 2045 | 0.441 | 0.199 |
| BASE | later steps | 372 | 4136 | 89 | 0.978 | 0.980 |
| DRAFT-4 | all steps | 416 | 4085 | 309 | 0.924 | 0.979 |
| DRAFT-4 | first step | 44 | 3660 | 2165 | 0.408 | 0.022 |
| DRAFT-4 | later steps | 372 | 4136 | 89 | 0.978 | 0.980 |

DRAFT-4 vs BASE, uncached vs cached:

| Run | Step speedup [95% CI] | Episode speedup [95% CI] | Episodes faster | BASE prefill share | Decode speedup | Amdahl prediction | BASE mean step (s) | Spec/BASE prefill time |
|---|---|---|---|---|---|---|---|---|
| uncached | 0.940 [0.932, 0.948] | 0.940 [0.929, 0.952] | 0.091 | 0.774 | 1.157 | 0.944 | 4.323 | 1.116 |
| cached | 1.102 [1.060, 1.144] | 1.102 [1.055, 1.143] | 0.818 | 0.233 | 1.193 | 1.110 | 1.287 | 1.106 |

Effect of the cache itself (same steps, latency ratio):

- BASE cached vs BASE uncached: 3.359x [3.104, 3.642] over 208 steps
- DRAFT-4 cached vs DRAFT-4 uncached: 3.939x [3.588, 4.365] over 208 steps
- DRAFT-4 cached vs BASE uncached: 3.703x [3.377, 4.107] over 208 steps

<!-- cache_followup:end -->
