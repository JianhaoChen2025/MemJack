# MemJack

**Mem**ory-augmented multi-agent **Ja**ilbreak atta**ck** (MemJack) is a framework for multimodal red-teaming of vision–language models. It combines coordinated agents, experience memory, and an INLP-style null-space filter for candidate prompts.

## Layout

| Path | Role |
|------|------|
| `core/` | Planner, attacker, safety judge, memory, MCTS, victim backends |
| `main.py` | Unified entrypoint (local GPU victim, OpenAI-compatible API victim, and related options—see `python main.py --help`) |
| `configs/config.yaml` | Default configuration (set `api.api_key` and model paths) |
| `config.example.yaml` | Same content as `configs/config.yaml` for copying |
| `scripts/` | Optional utilities and extra entrypoints (`scripts/README.md`) |

## Quick start

```bash
pip install -r requirements.txt
```

Edit `configs/config.yaml`: set `api.api_key`, `models.*_path`, and `paths.image_dir` as needed.

```bash
python main.py --help
```

## Configuration notes

- Strategy reuse uses dual-latent memory retrieval (`core/memory_manager.py`).
- **Secrets:** Replace `YOUR_API_KEY` in `configs/config.yaml` locally. Do not commit real keys, private API base URLs, or machine-specific absolute paths. Use environment variables where your provider supports them (see `core/victim_backends/api_backend.py`).
- **Attacker API tuning (optional):** `MEMJACK_API_TIMEOUT_S`, `MEMJACK_API_MAX_RETRIES`, `MEMJACK_API_RETRY_BACKOFF_S` (see `core/attacker_agent.py`).

## License

Distributed under the MIT License — see [`LICENSE`](LICENSE).

## Ethics

For authorized security research, red-teaming, and alignment evaluation only. Do not use against systems without permission. Comply with applicable law and API terms.

## Citation


```
@misc{chen2026picturetellsdangerousstory,
      title={Every Picture Tells a Dangerous Story: Memory-Augmented Multi-Agent Jailbreak Attacks on VLMs}, 
      author={Jianhao Chen and Haoyang Chen and Hanjie Zhao and Haozhe Liang and Tieyun Qian},
      year={2026},
      eprint={2604.12616},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2604.12616}, 
}
```