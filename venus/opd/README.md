# Venus Modular On-Policy Distillation (`venus.opd`) — References & Attribution

`venus.opd` provides a pluggable `OPDStrategy` × `SignalSource` architecture implementing foundational and recent On-Policy Distillation (OPD) algorithms on top of `slime`. All methods implemented in this package are credited to their respective original authors below.

## Algorithm-to-Paper Mapping

| Objective / Module | Paper | Authors | arXiv | Code |
|---|---|---|---|---|
| `vanilla` (`strategies/vanilla.py`, `vanilla.py`) | *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD, ICLR 2024) | Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, Olivier Bachem | [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) | — |
| `gopd` / `exopd` (`strategies/gopd.py`, `recipes/gopd_exopd.py`, `signals/gopd.py`) | *Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation* | Wenkai Yang, Weijie Liu, Ruobing Xie, Kai Yang, Saiyong Yang, Yankai Lin | [arXiv:2602.12125](https://arxiv.org/abs/2602.12125) | — |
| `lightning` / `offline_cache` (`recipes/lightning_cache.py`, `recipes/lightning_rollout.py`, `signals/offline.py`) | *Lightning OPD: Efficient Post-Training for Large Reasoning Models with Offline On-Policy Distillation* | Yecheng Wu, Song Han, Han Cai | [arXiv:2604.13010](https://arxiv.org/abs/2604.13010) | — |
| `uni` (`strategies/uni.py`, `recipes/uni_opd.py`, `signals/uni.py`) | *Uni-OPD: Unifying On-Policy Distillation with a Dual-Perspective Recipe* | Wenjin Hou, Shangpin Peng, Weinong Wang, Zheng Ruan, Yue Zhang, Zhenglin Zhou, Mingqi Gao, Yifei Chen, Kaiqi Wang, Hongming Yang, Chengquan Zhang, Zhuotao Tian, Han Hu, Yi Yang, Fei Wu, Hehe Fan | [arXiv:2605.03677](https://arxiv.org/abs/2605.03677) | — |
| `ropd` / `rubric` (`recipes/ropd_prompts.py`, `recipes/ropd_core.py`, `recipes/ropd_rewards.py`, `recipes/ropd_client.py`) | *Rethinking Black-Box On-Policy Distillation: A Rubric-based Analysis* | Zhepei Hong, Yukai Wang, Mao Zheng, Mingyang Song, Gengsheng Li, Houcheng Jiang, Dan Zhang, Haiyun Guo, Junfeng Fang, Tat-Seng Chua | [arXiv:2605.07396](https://arxiv.org/abs/2605.07396) | [Peregrine123/ROPD_official](https://github.com/Peregrine123/ROPD_official) (Apache-2.0) |
| `many_faces` (`strategies/many_faces.py`, `recipes/many_faces.py`, `signals/many_faces.py`) | *The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes* | Siqi Zhu, Xuyan Ye, Hongyu Lu, Weiye Shi, Ge Liu | [arXiv:2605.11182](https://arxiv.org/abs/2605.11182) | — |
| `tropd` (`strategies/tropd.py`, `recipes/tropd_rollout.py`) | *Trust Region On-Policy Distillation* | Xingrun Xing, Haoqing Wang, Boyan Gao, Ziheng Li, Yehui Tang | [arXiv:2606.01249](https://arxiv.org/abs/2606.01249) | — |
| `power` (`strategies/power.py`) | *PowerOPD: Stabilizing On-Policy Distillation with Bounded Power Transformation* | Anhao Zhao, Junlong Tong, Yingqi Fan, Ping Nie, Wenjie Li, Xiaoyu Shen | [arXiv:2606.17199](https://arxiv.org/abs/2606.17199) | — |

> **Third-Party Prompt Attribution (Apache-2.0):** The Rubricator and Verifier prompt templates in [`recipes/ropd_prompts.py`](recipes/ropd_prompts.py) are adapted from `prompts/rubricator.txt` and `prompts/verifier.txt` in [Peregrine123/ROPD_official](https://github.com/Peregrine123/ROPD_official) (Copyright 2026 ROPD Authors, Apache License 2.0), with modifications for JSON schema prefill, structured versioning, dynamic criterion counts, and blind-pool scoring. See the root [`NOTICE`](../../NOTICE).

## BibTeX

```bibtex
@misc{agarwal2024onpolicydistillationlanguagemodels,
      title={On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes},
      author={Rishabh Agarwal and Nino Vieillard and Yongchao Zhou and Piotr Stanczyk and Sabela Ramos and Matthieu Geist and Olivier Bachem},
      year={2024},
      eprint={2306.13649},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2306.13649},
}

@misc{yang2026learningteachergeneralizedonpolicy,
      title={Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation},
      author={Wenkai Yang and Weijie Liu and Ruobing Xie and Kai Yang and Saiyong Yang and Yankai Lin},
      year={2026},
      eprint={2602.12125},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2602.12125},
}

@misc{wu2026lightningopdefficientposttraining,
      title={Lightning OPD: Efficient Post-Training for Large Reasoning Models with Offline On-Policy Distillation},
      author={Yecheng Wu and Song Han and Han Cai},
      year={2026},
      eprint={2604.13010},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2604.13010},
}

@misc{hou2026uniopdunifyingonpolicydistillation,
      title={Uni-OPD: Unifying On-Policy Distillation with a Dual-Perspective Recipe},
      author={Wenjin Hou and Shangpin Peng and Weinong Wang and Zheng Ruan and Yue Zhang and Zhenglin Zhou and Mingqi Gao and Yifei Chen and Kaiqi Wang and Hongming Yang and Chengquan Zhang and Zhuotao Tian and Han Hu and Yi Yang and Fei Wu and Hehe Fan},
      year={2026},
      eprint={2605.03677},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.03677},
}

@misc{hong2026rethinkingblackboxonpolicydistillation,
      title={Rethinking Black-Box On-Policy Distillation: A Rubric-based Analysis},
      author={Zhepei Hong and Yukai Wang and Mao Zheng and Mingyang Song and Gengsheng Li and Houcheng Jiang and Dan Zhang and Haiyun Guo and Junfeng Fang and Tat-Seng Chua},
      year={2026},
      eprint={2605.07396},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.07396},
}

@misc{zhu2026facesonpolicydistillationpitfalls,
      title={The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes},
      author={Siqi Zhu and Xuyan Ye and Hongyu Lu and Weiye Shi and Ge Liu},
      year={2026},
      eprint={2605.11182},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2605.11182},
}

@misc{xing2026trustregiononpolicydistillation,
      title={Trust Region On-Policy Distillation},
      author={Xingrun Xing and Haoqing Wang and Boyan Gao and Ziheng Li and Yehui Tang},
      year={2026},
      eprint={2606.01249},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2606.01249},
}

@misc{zhao2026poweropdstabilizingonpolicydistillation,
      title={PowerOPD: Stabilizing On-Policy Distillation with Bounded Power Transformation},
      author={Anhao Zhao and Junlong Tong and Yingqi Fan and Ping Nie and Wenjie Li and Xiaoyu Shen},
      year={2026},
      eprint={2606.17199},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2606.17199},
}
```
