# CLM emulator

A dev stand-in for the bank CLM choice model. It is NOT the bank CLM. It lets the full stack answer chat turns on one machine with a local model in Ollama.

It serves `POST /v1/systemone` (request `{model, state, questions}`, reply `{answers: {name: {choice, probabilities}}}`) and `GET /healthz`. The request `model` field is ignored.

## How probabilities are computed

Per question, one `POST /api/chat` to Ollama (`temperature 0`, `logprobs`, `top_logprobs 20`). The criteria get single-character labels `A..Z`, `a..z` (at most 52; extra criteria are dropped with a warning). The model answers with one label. The emulator finds the last logprob entry whose token is that label and takes a softmax over the labels in its `top_logprobs`; absent labels get 0. If the answer is not a label, it retries once, then falls back to uniform probabilities and the first key. If Ollama is unreachable it returns 502.

Because the model reasons first, the label token is usually near-certain: probabilities are close to 0 and 1. The "no clear leader, ask the user" path is therefore rarely exercised here.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama address |
| `CLM_EMULATOR_MODEL` | `gpt-oss:20b` | Ollama model |
| `CLM_EMULATOR_THINK` | `low` | `false`, `true`, `low`, `medium`, `high` (gpt-oss cannot turn thinking off) |
| `CLM_EMULATOR_NUM_PREDICT` | `512` | Token limit per question, thinking included |
| `CLM_EMULATOR_CONCURRENCY` | `2` | Parallel Ollama calls |
| `CLM_EMULATOR_TIMEOUT_SEC` | `120` | Ollama call timeout |
