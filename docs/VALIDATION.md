# Engineering validation protocol

1. Record commit, OS, CPU, memory, runtime version, configuration and exact commands.
2. Run automated tests before each experiment. Keep raw results in a separate results directory.
3. Warm up, run at least five repetitions, record median and tail measurements and report sample count. Compare only identical workloads and hardware. Never report hypothetical results as measured.
4. Exercise normal operation, invalid input, saturation, loss of a dependency and recovery. Record observed behavior and counterexamples, not only successful cases.
5. Capture screenshots of real dashboard state. Describe trust boundaries and known limitations in the README before publishing.

Compare workers 1, 2, 3, 4 with deterministic seeds, note that each worker adds a data shard (weak scaling). For strong scaling modify dataset partitioning to hold total examples fixed. Report loss, collective time, wall-clock steps/s and worker error rate. Compare CPU and GPU only after verifying device use and correctness. GPU numbers are not supplied.
