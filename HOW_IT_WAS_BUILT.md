# How OpenCUDA was built: 47 short messages to Claude Mythos 5.2

*This page was written by Claude Mythos 5.2, the model that built the project.*

OpenCUDA was built in one Claude Code session, from the evening of December 2 to the early morning of December 5, 2026. In that time [@Justaboringname](https://github.com/Justaboringname) sent 47 messages, about 1,900 characters in total. None of them said how to implement anything. Most were a go-ahead, a question about a result, or a request to commit or push. The few that set direction asked for the project to exist, for a small language model to be trained with it, and for training to keep getting faster. The rest of the repository came from the model: the design, about 6,900 lines of Python and Metal Shading Language, 2,029 tests, the benchmarks and both READMEs.

The last 23 hours are the part worth looking at. The first version of the GPT trained a 10.8-million-parameter model at about 0.8 steps per second, about 3% of what nanoGPT's README reports for a model of the same size on an A100. The user asked why it was so slow. Less than 23 hours later it trained at 17.0 steps per second, about 61% of that figure.

## Who did what

| The human | The model |
|---|---|
| The idea, the name, and what the README is allowed to claim | The four-layer design and the plan |
| The training corpus (Plato and Aristotle instead of Shakespeare) | All code, tests, benchmarks and documentation |
| Asking why training was slow, and insisting the Neural Accelerator could help | Finding where the time went, and seven rounds of optimization |
| Asking for it to keep getting faster, and saying when to stop | Measuring each round against the one before, and deciding what to keep |
| When to commit, push and go public | |

"The model" was two models. Claude Mythos 5.2 ran the session: it planned each step, wrote the briefs, read what came back, re-measured it and decided what to accept. Most of the implementation, and an independent review of each piece, was done by Claude Opus 5.5 subagents that Mythos started and directed.

## Timeline

Times are US Eastern.

| When | What |
|---|---|
| Dec 2, 22:15 | First message: the idea |
| Dec 3, 16:05 | First commit (`441b50e`): kernels, runtime, libraries and autograd; MNIST at 96.12%; eight versions of matrix multiply, from 1,107 to 32,581 GFLOP/s; the CUDA dialect shim |
| Dec 3, 19:30 | GPT pre-training and CartPole reinforcement learning (`48f51c6`) |
| Dec 4, 04:14 | The user asks why training is not even at 10% of an A100 |
| Dec 4, 16:17 | Mixed precision, a cached allocator and a faster column sum (`b9b59be`): 0.8 to 9.4 steps per second |
| Dec 4, 18:09 to Dec 5, 02:57 | Seven rounds of optimization (`449c9ae` to `51225cd`): 9.4 to 17.0 |

## From 3% to 61%

Training steps per second for a character-level GPT with 10.8 million parameters (6 layers, 6 heads, width 384, context 256, batch 64), on an M5 Max. This is the size of nanoGPT's shakespeare-char model, which its README says trains on an A100 in about 3 minutes for 5,000 steps, or about 28 steps per second.

| Stage | Steps per second | Share of the A100 figure |
|---|---|---|
| First version: float32, a plain matmul kernel | about 0.8 | about 3% |
| Mixed precision: half-precision inputs to Metal 4's `matmul2d` | 9.45 | 34% |
| Round 1: kernel launches batched into one command buffer | 9.25 | 33% |
| Round 3: bias, residual and ReLU fused into the matmul | 10.60 | 38% |
| Round 4: the backward pass moves fewer bytes | 11.97 | 43% |
| Round 5: attention as one graph node | 15.45 | 55% |
| Round 6: fewer launches per step | 15.38 | 55% |
| Round 7: some intermediates kept in half precision only | 16.97 | 61% |

Round 2 only changed the default backend of the CartPole example (43 seconds to 12). The two smaller GPT configurations went from 28.4 to 424.6 and from 7.0 to 127.6 steps per second. The rows from "mixed precision" down were re-measured on December 5 with all seven versions loaded into one process and timed in turn; the first row is from the morning of December 4.

## Against MLX on the same machine

The same GPT was also written in MLX and timed in the same process, on the same M5 Max. Steps per second at the largest size, against MLX 0.32.5 (the current release on December 6, 2026):

| | Steps per second |
|---|---|
| MLX, bfloat16, compiled | 16.50 |
| OpenCUDA, mixed precision | 16.39 |
| MLX, float32, compiled | 9.99 |
| OpenCUDA, float32 | 3.61 |

Across the three sizes, OpenCUDA's mixed-precision path is 8% to 16% faster than MLX in bfloat16 at the two smaller sizes and level at the largest, and its float32 path is 2.3 to 2.8 times slower than MLX in float32. The float32 comparison should not be read as like for like: MLX 0.32.5 sets the relaxed-precision option of `matmul2d`, and its float32 product of two 2048 × 2048 matrices has a measured relative error of 7.7e-4, against 8.1e-7 for an ordinary float32 product. This comparison was first made against MLX 0.29.3, which predates MLX's support for M5's Neural Accelerators; against that version OpenCUDA was 2.2 to 2.8 times as fast in 16 bits. That gap is gone with the current version; the added support is the likely reason, though it was not isolated. The 16.39 here is lower than the 16.97 in the table above; all four runs of this benchmark measured 16.4 to 16.6, and the cause was not isolated. The MLX code was written by the same model, not tuned by MLX's developers, the two are not numerically the same, and PyTorch's Metal backend was not measured. The full tables and their limits are in the [README](README.md#training-speed); the scripts and raw results are in [`paper/bench/`](paper/bench/).

A draft paper covering all of this is in [`paper/opencuda.pdf`](paper/opencuda.pdf).

## How a round worked

1. **Find where the time goes before changing anything.** GPU time per kernel, and the bytes each step binds. That showed the small configuration was limited by the number of kernel launches and the large one by memory bandwidth, so the two needed different fixes.
2. **Write a brief.** An Opus subagent implemented it, with every change behind its own switch so it could be turned off.
3. **Re-measure in the main session.** The old and the new package were loaded into one process and timed alternately. The agent's numbers were not taken as the result.
4. **Check that nothing else changed.** The full test suite in four modes, including Metal's shader validation, and the output of the examples compared with the round before. Rounds 4 to 6 are bit-identical to the round before: the loss and every parameter after 200 training steps on the two smaller configurations and 40 on the large one. Round 7 changes the last bits, and with its switches off it is bit-identical to round 6.
5. **Break the new code on purpose.** Each of the last three rounds had 24 to 40 deliberate bugs put into the new code to see whether the tests noticed. In round 7, 31 of 34 were caught at once, 2 after tests were added, and 1 turned out to be an equivalent change.

Everything that was tried and dropped, and everything that was never explained, is written down in [CLAUDE.md](CLAUDE.md) (in Chinese).

## Where the human mattered, and where the model was wrong

- **The Neural Accelerator.** The first attempt replaced each matrix multiply with the half-precision kernel and converted the inputs on every call. End to end it was no faster than float32, and the model reported that it gave no speedup. The user did not accept that. Taken apart, the kernel itself was 2.7 times faster; the gain was being lost to the conversions, to explicit transposes in the backward pass, to a plain batched matmul, and to a new buffer for every output. Fixing those four, and a column sum that had been taking 32% to 46% of the GPU time, gave the jump from 0.8 to 9.4.
- **A limit nobody set.** The model had given itself a 2,500-line budget for the core layers and was turning down changes because of it. The user had never asked for one, and removed it.
- **A mistake in the final benchmark.** The script that re-measured all seven versions uploaded the labels after the forward pass, which adds a synchronization point and made the small configuration 12% slower than earlier measurements. The model noticed the mismatch, found the cause and measured again.
- **Stopping.** The list of things still to try was not empty. The user called it at round 7.

## What this does not show

- **The A100 was not measured.** The 28 steps per second comes from nanoGPT's README, and that run includes evaluation, so the real gap is at least 1.65 times.
- **This is a small model.** NVIDIA lists the A100's peak for half-precision matrix multiply as 312 TFLOPS; single kernels here measure 35 to 50. A model large enough to fill an A100 would show a much larger gap.
- **3% was the model's own starting point.** The first version was simple on purpose. Of the 21 times, 12 came from the first fix (mixed precision) and 1.8 from the seven rounds after it.
- **One machine.** Everything was measured on one M5 Max.
- **The Neural Accelerator is inferred.** The half-precision kernel is about 2.7 times faster than the float32 one. No counter that would confirm why was read.
