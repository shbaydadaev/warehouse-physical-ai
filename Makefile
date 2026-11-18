TRACER_ROS_DISTRO ?= jazzy
GO1_ROS_DISTRO ?= humble
PYTHON ?= .venv/bin/python

.PHONY: install test demo demo-mujoco sim-server models mcp-stdio docker-build docker-up-mixed docker-up-sim docker-up-edge

install:
	uv venv .venv
	uv pip install --python $(PYTHON) -e ".[dev]"

test:
	$(PYTHON) -m pytest -v

demo:
	$(PYTHON) -m warehouse_ai.cli mission --mode rehearsal --bridge mujoco

demo-mujoco:
	$(PYTHON) -m warehouse_ai.cli mission --mode rehearsal --bridge mujoco

sim-server:
	$(PYTHON) -m warehouse_ai.sim.mujoco_env --host 0.0.0.0 --tracer-port 9091 --go1-port 9092

models:
	$(PYTHON) -m warehouse_ai.cli models

mcp-stdio:
	$(PYTHON) -m warehouse_ai.mcp_server.server --transport stdio

docker-build:
	./scripts/build_ros2_matrix.sh $(TRACER_ROS_DISTRO) $(GO1_ROS_DISTRO)

docker-up-mixed:
	TRACER_ROS_DISTRO=$(TRACER_ROS_DISTRO) GO1_ROS_DISTRO=$(GO1_ROS_DISTRO) \
		docker compose -f docker/docker-compose.yml up --build

docker-up-sim:
	docker compose -f docker/docker-compose.yml --profile sim up --build

docker-up-edge:
	TRACER_ROS_DISTRO=$(TRACER_ROS_DISTRO) GO1_ROS_DISTRO=$(GO1_ROS_DISTRO) \
		docker compose -f docker/docker-compose.yml --profile edge-vlm up --build
