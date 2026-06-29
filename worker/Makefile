# Convenience targets for the GPU worker.
#
# Usage (from inside worker/):
#   make up          # start the dev worker (bind-mounted)
#   make logs        # follow logs
#   make restart     # restart after `git pull`
#   make update      # git pull + restart in one shot
#   make shell       # open a shell in the running container
#   make status      # healthcheck + active providers
#   make gpu         # show GPU stats from inside the container
#   make rebuild     # rebuild the image (only needed for pip dep changes)
#   make down        # stop the worker

COMPOSE       := docker compose
PROJECT_DIR   := $(shell pwd)
DEFAULT_SVC   := worker-dev

.PHONY: up down restart logs shell status gpu rebuild update clean pull

up:
	$(COMPOSE) up -d $(DEFAULT_SVC)

down:
	$(COMPOSE) down

restart:
	$(COMPOSE) restart $(DEFAULT_SVC)

logs:
	$(COMPOSE) logs -f --tail=100 $(DEFAULT_SVC)

shell:
	$(COMPOSE) exec $(DEFAULT_SVC) bash || $(COMPOSE) exec $(DEFAULT_SVC) sh

status:
	@echo "=== container ==="
	@docker ps --filter name=$(DEFAULT_SVC) --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
	@echo
	@echo "=== health endpoint ==="
	@curl -fsS http://localhost:$${WORKER_PORT:-9000}/health | python3 -m json.tool || echo "not reachable"

gpu:
	@$(COMPOSE) --profile tools run --rm nvidia-smi

# One-shot update: pull latest code and restart the container. Source changes
# (.py, env) take effect immediately because of bind mounts — no rebuild.
update:
	git pull --ff-only
	$(MAKE) restart
	@echo "==> worker restarted; tailing logs (Ctrl-C to exit)..."
	$(MAKE) logs

# Force a rebuild — only needed when worker/requirements.txt changes.
rebuild:
	$(COMPOSE) build --no-cache $(DEFAULT_SVC)
	$(COMPOSE) up -d $(DEFAULT_SVC)

# Pull fresh base image without rebuilding code layers.
pull:
	$(COMPOSE) pull

# Nuclear option: nuke the TRT engine cache. TensorRT will rebuild on next
# startup (~3 min). Use this when the model architecture changes.
clean:
	$(COMPOSE) down -v
	@echo "==> trt_cache and onnx_models volumes removed; will rebuild on next 'make up'"