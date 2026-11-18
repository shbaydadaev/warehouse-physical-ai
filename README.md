# Warehouse Physical AI — Multi-Robot Agent Stack (`Tracer 1.0` + `Unitree Go1`)

A modular, safety-gated **Physical AI** software stack combining **Multi-Distro ROS 2 Docker Isolation**, **Physics Simulation (`MuJoCo 4.0`, `Gazebo`, `NVIDIA Isaac Lab`)**, a **Model Context Protocol (MCP) Skill Server**, a **Deterministic Safety & Verification Sandbox**, **Hybrid Cloud (`Gemini` / `Claude` / `GPT`) + Local Open-Weights LLM/VLM Routing**, and **LangGraph Multi-Agent Orchestration** for heterogeneous warehouse fleets:

- **Tracer 1.0 Warehouse AMR** (`tracer_1`): Wheeled differential-drive heavy payload carrier (`<= 100 kg`, flat concrete aisles, SocketCAN `ugv_sdk` / `tracer_ros2` + Nav2).
- **Unitree Go1 Quadruped** (`unitree_go1`): Legged inspection scout (`unitree_legged_sdk` / `unitree_ros2`, stairs & ramps up to `35°`, 5x stereo/depth cameras, active-vision body pose pitching).

---

## 1. Best Cloud Frontier & Open-Weights LLM / VLM Choices for Robotics & Coding

Configured in [`config/models.yaml`](config/models.yaml) and routed automatically with live health-probing and fallback in [`HybridModelRouter`](src/warehouse_ai/models/router.py):

### A. Cloud Frontier Models (`Gemini`, `Claude`, `GPT`)
| Model Family | Recommended API Models | Best Role in Robotics Stack | Why It Excels in Robotics & Coding |
| :--- | :--- | :--- | :--- |
| **Google Gemini** (`google_genai`) | **`Gemini Robotics ER 2`** (`gemini-robotics-er-2-preview`), **`Gemini 4 Carbon`** (`gemini-4-carbon`), **`Gemini 3.8 Flash`** | **Embodied Spatial Reasoning, Video Tracking & Multimodal Planning** | `Gemini Robotics ER 2` is purpose-built for embodied reasoning: processes continuous video/image/audio streams to output 2D/3D spatial pointing coordinates, track task progress, and invoke robot tools; `Gemini 4 Carbon` adds 1M-token multimodal coding & fleet reasoning. |
| **Anthropic Claude** (`anthropic`) | **`Claude Opus 5.5`** (`claude-opus-5-5`), **`Claude Sonnet 5.5`** (`claude-sonnet-5-5`), **`Claude Fable 5.2`** (`claude-fable-5-2`) | **Agentic ROS 2 Coding, MCP Tool Orchestration & Safety Reasoning** | Industry-leading agentic software engineering (ROS 2 C++/Python nodes, BehaviorTrees, launch files), strict MCP JSON schema adherence (`Sonnet 5.5`), and deep long-horizon constraint verification (`Fable 5.2`). |
| **OpenAI GPT** (`openai`) | **`GPT-6.2 Astra`** (`gpt-6.2-astra`), **`GPT-6.2 Sol`** (`gpt-6.2-sol`), **`GPT-4o`** | **Zero-Shot System-2 Supervision & Active Vision** | Validated across real-world mobile manipulators (including AgileX Tracer bases) and Unitree robots for active-vision camera repositioning, multi-step System-2 planning over System-0 controllers, and fast routine dispatch (`Sol`). |

### B. Local Workstation & On-Robot Jetson Open-Weights Models
| Role in Stack | Top Open-Weights Choice | Hardware Tier | Why It Excels in Robotics & Coding |
| :--- | :--- | :--- | :--- |
| **Embodied VLM & Robot Tool-Calling** | **`Qwen3.8-VL-32B` / `Qwen3.8-Flash-Next`** | Workstation / DGX (`vLLM` / `SGLang`) | SOTA open-weight embodied spatial grounding, camera calibration reasoning, and closed-loop robot tool harnesses (top open model on RoboDojo). |
| **Multi-Step Task Planning & Code/BT Gen** | **`DeepSeek V4-Pro`** (`DeepSeek-V4.1-Flash` for low latency) | Multi-GPU / DGX (`vLLM`) | MIT-licensed MoE (49B active, 1M context); strongest open model for formal constraint reasoning, ROS 2 node synthesis, and DAG failure recovery. |
| **Fast Agentic Tool Dispatch** | **`GLM-5.3` / `GLM-5.3-Flash`** | Single Workstation GPU | 200K sparse-attention context with high reliability on strict JSON/MCP tool schemas at low latency. |
| **Multi-Camera Scene Fusion** | **`Llama 4 Scout`** (17B active MoE) | Workstation GPU | Natively reasons across multi-image camera arrays (e.g., fusing Unitree Go1's 5 fisheye/depth views). |
| **Long-Horizon Shift Memory** | **`Kimi K3`** | Workstation / Local Cluster | Tracks cross-episode warehouse state changes and anomaly histories over multi-hour shifts. |
| **On-Robot Jetson Edge VLM (Offline Fallback)** | **`Gemma 4 26B-A4B`** (3.8B active MoE) & **`Gemma 4 E4B`** | **NVIDIA Jetson AGX Orin 64GB / Orin NX 16GB** (`Ollama` / `llama.cpp`) | Built-in thinking mode, visual pointing, rack barcode OCR, audio ASR, and native function calling at a 3.8B active compute footprint right on the robot when Wi-Fi drops. |

---

## 2. System Architecture & Multi-ROS 2 Docker Separation

```mermaid
flowchart TD
    User["Operator / WMS Natural Language Goal"] --> Supervisor["LangGraph FleetSupervisor"]
    Supervisor <--> Router["Hybrid Model Router (Gemini / Claude / GPT + Workstation vLLM + Jetson Ollama)"]
    Supervisor --> Go1Agent["Go1ScoutAgent (Inspection & Active Vision)"]
    Supervisor --> TracerAgent["TracerTransportAgent (Heavy Tote Transport)"]

    MCPClient["External MCP Clients (Claude Code / Desktop / OpenAI)"] --> MCPServer["MCPServer (stdio | streamable-http)"]
    Go1Agent --> Skills["Unified RobotSkillLibrary"]
    TracerAgent --> Skills
    MCPServer --> Skills

    Skills --> Verifier["Deterministic SafetyVerifier Sandbox (Geofence, Terrain, SOC, Kinematics, E-Stop)"]
    Verifier -->|"ws://tracer_amr:9091"| TracerDocker["Docker: tracer_amr (ROS_DISTRO=jazzy | humble | kilted)"]
    Verifier -->|"ws://unitree_go1:9092"| Go1Docker["Docker: unitree_go1 (ROS_DISTRO=humble | foxy)"]
    Verifier <-->|"--bridge mujoco"| MuJoCo["MuJoCo 4.0 Physics World (12-DoF Go1 + Differential Tracer 1.0)"]
```

---

## 3. Multi-Engine Simulation Testbed (`sim/`)

1. **MuJoCo 4.0 Live Physics (`sim/mujoco/warehouse_fleet.xml` + `src/warehouse_ai/sim/mujoco_env.py`)**:
   - Runs natively in Python (`--bridge mujoco`) or as a standalone dual-port rosbridge container (`warehouse-sim-server` on ports `9091` & `9092`).
   - Models the warehouse concrete floor, `aisle_1`/`aisle_3` racks, `mezzanine_b2` stair flight, `spill_hazard_bay` 11° ramp, `human_forklift_actor`, **Tracer 1.0** differential wheel velocity actuators + dynamic `MjModel.body_mass` payload updates (`0..100 kg`), and **Unitree Go1** 12-DoF joint PD actuators + 4x foot `touch` force sensors + rangefinder LiDAR.
2. **Gazebo Harmonic / Fortress (`sim/gazebo/warehouse_world.sdf` + `sim/gazebo/ros2_gz_sim.launch.py`)**:
   - DART 2ms physics warehouse world paired with `ros_gz_bridge` mapping `/tracer_1/*` and `/unitree_go1/*` topics across any `ROS_DISTRO`.
3. **NVIDIA Isaac Sim / Isaac Lab (`sim/isaac_lab/warehouse_fleet_env_cfg.py`)**:
   - `WarehouseIsaacLabConfig` defining parallel GPU PhysX 5 environments (`num_envs=64`), Go1 + Tracer USD articulations, and **Synthetic Domain Randomization** (floor friction, payload mass `0..100 kg`, CoM offsets, lighting lux, barcode textures, camera extrinsic jitter).

---

## 4. Quickstart

### Run Multi-Robot Mission Over Real MuJoCo 4.0 Physics
```bash
make install
make test
make demo-mujoco
make models
```

### Run Standalone MuJoCo Rosbridge Server or MCP Server
```bash
# Terminal 1: Start headless MuJoCo 4.0 rosbridge server on ports 9091 & 9092
.venv/bin/warehouse-sim-server

# Terminal 2: Start MCP Server for Claude Code / Desktop / Cursor
.venv/bin/warehouse-mcp-server --transport stdio
```

### Build & Run Isolated Multi-ROS 2 Docker Containers
```bash
./scripts/build_ros2_matrix.sh jazzy humble

# Or run the containerized MuJoCo physics stack via Docker Compose:
docker compose -f docker/docker-compose.yml --profile sim up --build
```
