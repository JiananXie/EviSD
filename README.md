<h1 align="center">EviSD: Evidence-Conditioned Self-Distillation for Search-Augmented Agents</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2608.01359"><img src="https://img.shields.io/badge/arXiv-2608.01359-B31B1B?logo=arxiv&amp;logoColor=white" alt="EviSD paper on arXiv"></a>
  <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models%20%26%20Data%20Coming%20Soon-FFD21E" alt="Models and data coming soon on Hugging Face">
</p>


## <img src="https://api.iconify.design/fluent-emoji-flat/megaphone.svg" width="28" height="28" align="absmiddle" alt=""> News

- **[2026.08.04]** We released the code for EviSD.

## <img src="https://api.iconify.design/fluent-emoji-flat/brain.svg" width="28" height="28" align="absmiddle" alt=""> Overview

EviSD is an evidence-conditioned self-distillation method for search-augmented agents. It constructs per-sample privileged context from evidence, measures the teacher-student gap on action tokens, and uses the distillation signal to modulate GRPO credit assignment.  

<p align="center">
  <img src="figures/framework.png" width="100%" alt="Overview of the EviSD method">
</p>
<p align="center"></p>

## <img src="https://api.iconify.design/fluent-emoji-flat/hammer-and-wrench.svg" width="28" height="28" align="absmiddle" alt=""> Environment


```bash
conda create -n evisd python=3.10.15 -y
conda activate evisd
conda install numpy=1.26.4 -y

pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
pip install -r requirements.txt

cd agent_system/environments/env_package/search/third_party
pip install -e .
pip install gym==0.26.2
cd ../../../../../
```

### <img src="https://api.iconify.design/fluent-emoji-flat/broom.svg" width="20" height="20" align="absmiddle" alt=""> Data preprocessing

Download `train.parquet` and `test.parquet` from the [nq_hotpotqa_train](https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train) dataset and place them under `data/nq_hotpotqa_train/`. Then process the data with the following command:

```bash
python examples/data_preprocess/preprocess_search_r1_dataset.py \
  --local_data_dir data/nq_hotpotqa_train \
  --local_dir data/searchR1_processed_direct
```

### <img src="https://api.iconify.design/fluent-emoji-flat/magnifying-glass-tilted-right.svg" width="20" height="20" align="absmiddle" alt=""> Retrieval service

Download the [e5-base-v2](https://huggingface.co/intfloat/e5-base-v2) retriever, the prebuilt [wiki-18-e5-index](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index), and the [wiki-18-corpus](https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus). Place the retriever under `data/e5-base-v2/`, and place `part_aa`, `part_ab`, and `wiki-18.jsonl.gz` under `data/`. Then prepare the index and corpus:

```bash
cat data/part_aa data/part_ab > data/e5_Flat.index
gzip -d data/wiki-18.jsonl.gz
```
Start the retrieval server in a separate terminal and keep it running during training:

```bash
conda activate evisd
bash retrieval_launch.sh
```

The service listens at `http://0.0.0.0:8000/retrieve` and returns the top three retrieved documents by default.

### <img src="https://api.iconify.design/fluent-emoji-flat/rocket.svg" width="20" height="20" align="absmiddle" alt=""> Training


Download the required base model and place it under `models/Qwen/<model-name>/`. The repository provides the following EviSD recipes:

| Base model | Training script |
| --- | --- |
| Qwen2.5-7B-Instruct | `examples/evisd_trainer/run_search_7b_n8_lambda0.2_beta5.sh` |
| Qwen2.5-3B-Instruct | `examples/evisd_trainer/run_search_3b_n8_lambda0.2_beta5.sh` |
| Qwen3-1.7B | `examples/evisd_trainer/run_search_1.7b_n8_lambda0.2_beta5.sh` |

For example, run the 7B configuration with:

```bash
bash examples/evisd_trainer/run_search_7b_n8_lambda0.2_beta5.sh
```
Baseline and ablation recipes are also available in `examples/`.

## <img src="https://api.iconify.design/fluent-emoji-flat/handshake.svg" width="28" height="28" align="absmiddle" alt=""> Acknowledgements

This project builds on [SDAR](https://github.com/ZJU-REAL/SDAR), [verl-agent](https://github.com/langfengQ/verl-agent), [veRL](https://github.com/volcengine/verl), and [Search-R1](https://github.com/PeterGriffinJin/Search-R1). We thank the authors of these projects for their contributions to the open-source community.

## <img src="https://api.iconify.design/fluent-emoji-flat/bookmark-tabs.svg" width="28" height="28" align="absmiddle" alt=""> Citation

If you find our work helpful, please consider citing:

```bibtex
@misc{xie2026evisdevidenceconditionedselfdistillationsearchaugmented,
      title={EviSD: Evidence-Conditioned Self-Distillation for Search-Augmented Agents}, 
      author={Jianan Xie and Xin Sun and Zhongqi Chen and Xing Zheng and Shu Wu and Bowen Song and Liang Wang},
      year={2026},
      eprint={2608.01359},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.01359}, 
}
```
