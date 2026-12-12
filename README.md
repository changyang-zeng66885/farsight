# Louder from Afar: Distance-Calibrated KV Cache Eviction





## Overview

The key--value (KV) cache is a dominant memory bottleneck in long-context LLM inference, and cache eviction relieves it by discarding the KV pairs least likely to be needed again. Prevailing methods---including H2O, SnapKV, and KVzip---decide what to keep on a single premise: importance persists. They read importance from the attention matrix, treating an attention weight as equally strong evidence regardless of how far it reached. Attention, however, is predominantly local, so a large weight can mark a token that served its immediate neighborhood but is unlikely to be needed later. We argue that what persists is not importance in general but long-range importance, and formulate the hypothesis of long-range importance persistence: a token that is long-range important in the observed context tends to remain long-range important in the context still to come. Attention, in other words, speaks louder from afar. We realize this as a calibration rather than as a new score. FarSight rescales every attention observation by a distance-dependent calibration coefficient fitted offline on a small calibration set, and then defers to the host method's unchanged aggregation and selection. Applied to KVzip, FarSight improves the LongBench 16-task macro-average at every budget on both Qwen3-4B and Qwen3-8B, including gains of 9.5 and 10.4 points, respectively, at a 512-token budget. On Qwen3-4B at that budget, it raises Passage Retrieval from 11.0 to 91.5, compared with 97.0 under full-cache inference. On both Qwen3-4B and Qwen3-8B, FarSight also improves the RULER contextual average in every reported configuration, with no retraining and no increase in peak decoding memory.


![](assets/fig_intro_locality.png)
Figure: Locally important vs. long-range important tokens(constructed example, not measured attention). (a) A large weight spanning two tokens closes a local pattern but need not remainuseful.(b)An equally large weight spanning thousands of tokens marks a key that later queries reach for again. Magnitude alone does not distinguish the two; a distance indexed calibration coefficient cd can rescale their evidence.



## Environments

```bash
conda create -yn farsight_env python=3.9
conda activate farsight_env
pip install torch torchvision torchaudio
pip install transformers==4.57.3 accelerate datasets evaluate wandb scikit-learn scipy sentencepiece fuzzywuzzy
```


## Usage

### 1. Fit

```bash
export CUDA_VISIBLE_DEVICES="0"
cd /root_dir/farsight
conda activate farsight_env

python3 scripts/evaluate_kvzip_distance_max.py \
  --model /path/to/models/Qwen3-8B \
  --data /path/to/LongAlign-10k/long.jsonl \
  --no-evaluate-nnls \
  --train-start-index 0 \
  --num-train-samples 128 \
  --eval-start-index 128 \d
  --num-eval-samples 128 \
  --max-context-tokens 8192 \
  --kvzip-chunk-size 2000 \
  --query-chunk-size 128 \
  --max-answer-tokens 256 \
  --sink-size 32 \
  --recent-size 512 \
  --kv-budget 2048 \
  --gqa-reduce max \
  --feature-reduce max \
  --target-reduce max \
  --fit-methods max_weighted_alternating \
  --fit-reservoir-size 16384 \
  --fit-batch-size 1024 \
  --alternating-iterations 20 \
  --uniform-bucket-width 1 \
  --device cuda:0 \
  --output-dir artifacts/q3-8b-kvzip_distance_uniform1_128samples_1025
```


### 2. Longbench

```bash
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
cd /root_dir/farsight

MODEL=/path/to/models/Qwen3-8B  \
DATA_DIR=/path/to/LongBench/data \
COEFFICIENTS=/root_dir/farsight/artifacts/q3-8b-kvzip_distance_uniform1_128samples_1025/max_weighted_coefficients.npz \
METHODS="fullcache kvzip_max max_weighted_alternating" \
TASKS="qasper multifieldqa_en hotpotqa 2wikimqa musique gov_report qmsum multi_news" \
SAMPLES=50 \
DEVICES="cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5 cuda:6 cuda:7" \
KV_BUDGET=1024 \
RECENT_SIZE=256 \
bash scripts/run_longbench_comparison.sh
```


### 3.Efficiency 


```bash
export CUDA_VISIBLE_DEVICES="0"
cd /root_dir/farsight
conda activate farsight_env

MODEL=/path/to/models/Qwen3-8B
COEFFICIENTS=/root_dir/farsight/artifacts/q3-8b-kvzip_distance_uniform1_128samples_1025/max_weighted_coefficients.npz \
METHODS="fullcache kvzip_max max_weighted_alternating" \
START_INDEX=256 \
NUM_SAMPLES=30 \
MAX_CONTEXT_TOKENS=16384 \
MAX_ANSWER_TOKENS=256 \
KV_BUDGET=2048 \
PREFILL_CHUNK_SIZE=128 \
KVZIP_CHUNK_SIZE=2000 \
PPL_CHUNK_SIZE=128 \
OUTPUT=/root_dir/farsight/artifacts/kvzip_efficiency/ragged.json \
bash scripts/run_efficiency_benchmark.sh
```


### 4. RULER

Prepare data (only need to run once):
```bash
cd /root_dir/farsight
bash scripts/setup_ruler.sh

LENGTHS="8192 16384" \
SAMPLES=500 \
bash scripts/prepare_ruler_data.sh
```

```bash
cd /root_dir/farsight

DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" \
LENGTHS="16384" \
BUDGET_CONFIGS="512:128" \
METHODS="fullcache kvzip_max max_weighted_alternating" \
SAMPLES=100 \
bash scripts/run_ruler_comparison.sh
```