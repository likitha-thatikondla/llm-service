## Model Latency Comparison

| Provider | Model | Successful | Avg TTFT (ms) | Avg Latency (ms) | Success Rate |
|---|---|---:|---:|---:|---:|
| GEMINI | `gemini-3.5-flash-lite` | 9/9 | 548.72 | 733.91 | 100.00% |
| GROQ | `openai/gpt-oss-20b` | 9/9 | 379.47 | 441.91 | 100.00% |
| NVIDIA | `nvidia/nemotron-3.5-super-vl-120b-a12b` | 9/9 | 302.20 | 590.54 | 100.00% |

Methodology: Three prompts, three repetitions per provider, sequential streaming requests. One warm-up request per provider was excluded. Cache and fallback were bypassed. Latency averages include successful requests only.
