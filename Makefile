# SPDX-License-Identifier: Apache-2.0
# Convenience Makefile for building, verifying, and pushing the Intel Gaudi2
# vllm-gaudi Docker image and local Qwen4 Direct 3-Engine / TPC-C kernels.
#
# Optional local overrides (gitignored): create `.make.env` in the repo root, e.g.:
#   IMAGE = docker.io/klzsysy/vllm-gaudi
#   STAGING_IMAGE = my.internal.registry/gaudi/vllm-gaudi
#   PIP_INDEX_URL = https://mirrors.sustech.edu.cn/pypi/web/simple

-include .make.env

DOCKER             ?= docker
DOCKERFILE         ?= Dockerfile.gaudi2
IMAGE              ?= docker.io/klzsysy/vllm-gaudi
STAGING_IMAGE      ?=
EXTRA_IMAGES       ?=
TAG                ?= gaudi2-1.24.2
MODEL_SUFFIX       ?= qwen4
ALSO_LATEST        ?= 1
BASE_IMAGE         ?= intel/gaudi-pytorch-installer:1.24.2-481-ptfork-2.13.0-ubuntu24.04
VLLM_COMMIT        ?= 937ab3837e9b19af5e79681c800e3c2edd3920e5
VLLM_VERSION       ?= 0.33.0.dev0
VLLM_GAUDI_VERSION ?= 0.33.0.dev0
PIP_INDEX_URL      ?= https://mirrors.sustech.edu.cn/pypi/web/simple
BUILD_QWEN4_TPC    ?= 1
MAX_JOBS           ?= 4
DOCKER_BUILD_FLAGS ?=
PYTHON             ?= python3

TAG_LIST := $(TAG)
ifneq ($(strip $(MODEL_SUFFIX)),)
TAG_LIST += $(TAG)-$(MODEL_SUFFIX)
endif
ifeq ($(ALSO_LATEST),1)
TAG_LIST += latest
endif

PRIMARY_REF  := $(IMAGE):$(TAG)
PUBLIC_TAGS  := $(foreach s,$(TAG_LIST),$(IMAGE):$(s))
STAGING_TAGS := $(if $(strip $(STAGING_IMAGE)),$(foreach s,$(TAG_LIST),$(STAGING_IMAGE):$(s)))
EXTRA_TAGS   := $(foreach r,$(EXTRA_IMAGES),$(foreach s,$(TAG_LIST),$(r):$(s)))
ALL_TAGS     := $(PUBLIC_TAGS) $(STAGING_TAGS) $(EXTRA_TAGS)
TAG_ARGS     := $(foreach t,$(ALL_TAGS),-t $(t))

.DEFAULT_GOAL := help

.PHONY: help build docker-build verify docker-verify tag push push-staging push-public docker-push release docker-release kernels test

help:
	@echo "vllm-gaudi Gaudi2 build & release targets:"
	@echo "  make build          Build Docker image ($(TAG_LIST))"
	@echo "  make verify         Run offline sanity checks inside the built Docker image"
	@echo "  make tag            Re-tag $(PRIMARY_REF) onto all configured tags"
	@echo "  make push-staging   Push STAGING_IMAGE tags only (fast internal validation)"
	@echo "  make push-public    Push IMAGE (Docker Hub) tags only (after validation)"
	@echo "  make push           Push all configured tags (PUBLIC + STAGING + EXTRA)"
	@echo "  make release        One-command build -> verify -> push"
	@echo "  make kernels        Build 27 Stage 0 TPC-C + Direct 3-Engine kernels locally"
	@echo "  make test           Run Qwen4 HPU/CPU unit tests locally"
	@echo ""
	@echo "Overridable variables (or set in gitignored .make.env):"
	@echo "  IMAGE=$(IMAGE)"
	@echo "  STAGING_IMAGE=$(STAGING_IMAGE)"
	@echo "  EXTRA_IMAGES=$(EXTRA_IMAGES)"
	@echo "  TAG=$(TAG)  MODEL_SUFFIX=$(MODEL_SUFFIX)  ALSO_LATEST=$(ALSO_LATEST)"
	@echo "  TAG_LIST=$(TAG_LIST)"
	@echo "  BASE_IMAGE=$(BASE_IMAGE)"
	@echo "  VLLM_COMMIT=$(VLLM_COMMIT)"
	@echo "  PIP_INDEX_URL=$(PIP_INDEX_URL)"
	@echo "  MAX_JOBS=$(MAX_JOBS)  DOCKER_BUILD_FLAGS=$(DOCKER_BUILD_FLAGS)"

docker-build: build
build:
	@echo "[Makefile] Building $(ALL_TAGS)"
	$(DOCKER) build \
		-f $(DOCKERFILE) \
		--build-arg BASE_IMAGE="$(BASE_IMAGE)" \
		--build-arg VLLM_COMMIT="$(VLLM_COMMIT)" \
		--build-arg VLLM_VERSION="$(VLLM_VERSION)" \
		--build-arg VLLM_GAUDI_VERSION="$(VLLM_GAUDI_VERSION)" \
		--build-arg PIP_INDEX_URL="$(PIP_INDEX_URL)" \
		--build-arg BUILD_QWEN4_TPC="$(BUILD_QWEN4_TPC)" \
		--build-arg MAX_JOBS="$(MAX_JOBS)" \
		$(DOCKER_BUILD_FLAGS) \
		$(TAG_ARGS) \
		.
	@set -e; \
	for t in $(ALL_TAGS); do \
		$(DOCKER) image inspect "$$t" --format "{{.Id}}  $$t  ({{.Architecture}})" | sed 's/^sha256://'; \
	done

tag:
	@set -e; \
	for t in $(ALL_TAGS); do \
		if [ "$$t" != "$(PRIMARY_REF)" ]; then \
			echo "[Makefile] Tagging $(PRIMARY_REF) -> $$t"; \
			$(DOCKER) tag "$(PRIMARY_REF)" "$$t"; \
		fi; \
	done

docker-verify: verify
verify:
	@echo "[Makefile] Verifying $(PRIMARY_REF) ..."
	$(DOCKER) run --rm --entrypoint bash "$(PRIMARY_REF)" -c '\
		set -euo pipefail; \
		bash -n /workspace/vllm-gaudi/examples/serve_qwen4_35b_a3b_gaudi2.sh; \
		bash -n /workspace/vllm-gaudi/examples/qwen4_service.sh; \
		python3 /workspace/vllm-gaudi/tools/build_qwen4_tpc.py --check; \
		python3 -c "\
import importlib.metadata as md, pathlib, sys; \
import torch, habana_frameworks.torch, vllm, vllm_gaudi; \
bdir = pathlib.Path(\"/workspace/vllm-gaudi/build/hpu\"); \
dk = sorted((bdir / \"direct_kernels\").glob(\"*.o\")); \
assert (bdir / \"_vllm_qwen4_direct.so\").is_file(); \
assert (bdir / \"vllm_mme_desc_gen\").is_file(); \
assert len(dk) >= 80, f\"Expected >=80 direct kernels, got {len(dk)}\"; \
sys.path.insert(0, str(bdir)); \
import _vllm_qwen4_direct; \
print(f\"[verify] OK: torch={torch.__version__} vllm={vllm.__version__} direct_kernels={len(dk)} direct_mod={_vllm_qwen4_direct.__file__}\"); \
"; \
		ls -lh /workspace/vllm-gaudi/build/hpu/_vllm_qwen4_direct.so \
		       /workspace/vllm-gaudi/build/hpu/vllm_mme_desc_gen \
		       /workspace/vllm-gaudi/build/hpu/libvllm_qwen4_tpc_bundle.so \
		       /workspace/vllm-gaudi/build/hpu/vllm_qwen4_tpc_bridge.so; \
	'

push-staging:
	@if [ -z "$(strip $(STAGING_TAGS))" ]; then \
		echo "[Makefile] ERROR: STAGING_IMAGE is empty. Pass STAGING_IMAGE=<registry/repo> or set it in .make.env." >&2; \
		exit 1; \
	fi
	@set -e; \
	for t in $(STAGING_TAGS); do \
		echo "[Makefile] Pushing staging $$t ..."; \
		$(DOCKER) push "$$t"; \
	done

push-public:
	@set -e; \
	for t in $(PUBLIC_TAGS); do \
		echo "[Makefile] Pushing public $$t ..."; \
		$(DOCKER) push "$$t"; \
	done

docker-push: push
push:
	@set -e; \
	for t in $(ALL_TAGS); do \
		echo "[Makefile] Pushing $$t ..."; \
		$(DOCKER) push "$$t"; \
	done

docker-release: release
release: build verify push
	@echo "[Makefile] Release complete: $(ALL_TAGS)"

kernels:
	$(PYTHON) tools/build_qwen4_tpc.py --ensure
	$(PYTHON) tools/build_qwen4_tpc.py --check
	$(PYTHON) tools/build_qwen4_direct.py

test:
	PT_HPU_LAZY_MODE=0 \
	GC_KERNEL_PATH="$(CURDIR)/build/hpu/libvllm_qwen4_tpc_bundle.so" \
	pytest -q \
		tests/unit_tests/test_hpu_qwen4_direct.py \
		tests/unit_tests/test_hpu_qwen4_decode_prep.py \
		tests/unit_tests/test_hpu_qwen4_moe.py \
		tests/unit_tests/test_hpu_qwen4_tpc.py \
		tests/unit_tests/test_hpu_qwen4_prefix_cache.py \
		tests/unit_tests/test_hpu_concurrent_scheduler.py
