# DeepSeek V4.1 Flash on gfx938

The DAS `hcu` backend serves DeepSeek V4.1 Flash with channel-wise FP8
weights on one node with eight gfx938 GPUs. It uses the upstream K1, K2i and
K2 stage boundaries. LightOP HIP runs the mHC input mixer, paged FP4 index
scorer and sqrtsoftplus expert router. DAS runs prefill, the sparse attention
and projections, the original Triton expert GEMMs and RCCL collectives.
Ordinary decode graphs cover batch sizes 1–4 by default.

See [FlyDSL and HIP paths](flydsl-hip-paths.md) for the per-stage source mapping and stack profiling commands.

## Build and install

Use `sglang-das` main at `f0de515`. The nmz26 runtime is the
`20261120-1024-dpskv4` image with Python 3.10 and DTK 2604.1. Place the
`sglang-das` checkout beside this repository, or set `DAS_ROOT`.

The `sgl-amd-mono` wheel packages the Python HCU plugin and the upstream
sources. The gfx938 machine code is compiled into the LightOP wheel. Build
LightOP with the serving image's Torch and DTK and set
`PYTORCH_ROCM_ARCH=gfx938`. The Q/K SWA and compact TopK fusion tests use
LightOP `a42e515`, based on `master` at `183d217`. Reuse the compatible wheel
by setting `LIGHTOP_WHEEL` to its absolute path. To build it from the adjacent
LightOP checkout, run the following from this repository. Set
`LIGHTOP_ROOT=../lightop-dsv41-fusions` on nmz26.

```bash
lightop_repo=$(cd "${LIGHTOP_ROOT:-../lightop-mono-dsv41-gfx938}" && pwd -P)
lightop_build=$(mktemp -d /tmp/lightop-gfx938.XXXXXX)
mkdir "$lightop_build/source" "$lightop_build/wheels"
git -c "safe.directory=$lightop_repo" -C "$lightop_repo" \
    archive a42e515a39eea72fa41b7ccb0227035858cb70d3 | tar -xf - -C "$lightop_build/source"
PYTORCH_ROCM_ARCH=gfx938 MAX_JOBS=12 python3 -m pip wheel \
    --no-deps --no-build-isolation -w "$lightop_build/wheels" "$lightop_build/source"
LIGHTOP_WHEEL=$(find "$lightop_build/wheels" -name 'lightop-*.whl' -print -quit)
```

Build the repository wheel and install both into an isolated runtime.

```bash
export SGL_HCU_RUNTIME=/tmp/sgl-amd-mono-hcu-runtime
mono_wheels=$(mktemp -d /tmp/sgl-amd-mono-wheels.XXXXXX)
python3 -m pip wheel --no-deps --no-build-isolation -w "$mono_wheels" .
python3 -m pip install --no-deps --no-build-isolation \
    --target "$SGL_HCU_RUNTIME" "$LIGHTOP_WHEEL" "$mono_wheels"/sgl_amd_mono-*.whl
```

## Serve and verify TP8

The launcher uses the `/model/DeepSeek-V4.1-Flash-Channel-FP8` mount if present.
On nmz26 it finds `/model/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head`.
Set `DEEPSEEK_V41_FLASH_MODEL_PATH` to select another mount.

```bash
export RCCL_MODEL_MATCHING_DISABLE=1
export SGLANG_HCU_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE=0
export MEM_FRACTION_STATIC=0.85
export MOE_EP_SIZE=1
bash scripts/serve_fp8_tp8.sh hcu-graph
```

For parity testing with the launcher stopped, run the same batch 1 and batch 4
requests and the Chengdu chat through the DAS eager and HCU graph modes. The
script starts and stops each server on port 10128 and saves its response and logs.

```bash
python3 scripts/check_fp8_tp8.py --modes baseline-eager hcu-graph \
    --chat-prompts --chat-max-tokens 1000 --request-timeout 1200 \
    --output /tmp/sgl-amd-mono-tp8-acceptance
```

The single-device regression suite checks LightOP kernels and native
SGLang entry-point discovery.

```bash
export PYTHONPATH="${DAS_ROOT:-$PWD/../sglang-das}/python:$PWD:$PWD/test/hcu/kernels:$SGL_HCU_RUNTIME"
HIP_VISIBLE_DEVICES=0 python3 -m pytest -q test/hcu
```
