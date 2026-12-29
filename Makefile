# ============================================================
# team_memory — 常用命令入口
# 使用 make help 查看所有可用命令
# ============================================================

# Python 解释器：优先 .env 中的 PYTHON，其次自动探测 (.venv / conda env / system)
# 换电脑时只需改 .env 中的 PYTHON 即可
DOTENV_PYTHON  ?= $(shell grep -E '^PYTHON=' .env 2>/dev/null | sed 's/^PYTHON=//' | tr -d '"' | tr -d "'")
AUTO_PYTHON    ?= $(shell \
	if [ -x .venv/bin/python ]; then echo .venv/bin/python; \
	elif command -v conda >/dev/null 2>&1 && conda run -n team_memory python -c "pass" 2>/dev/null; then echo "conda run -n team_memory python"; \
	else echo python; fi)
PYTHON_BIN     ?= $(or $(DOTENV_PYTHON),$(AUTO_PYTHON))

# 屏蔽 jieba/pkg_resources 等第三方库的 DeprecationWarning；可覆盖：make web PYTHONWARNINGS=
export PYTHONWARNINGS ?= ignore::DeprecationWarning

# 测试默认走项目依赖（SQLAlchemy 2.x）。优先级：uv（含 dev 额外依赖里的 pytest）→ .venv python -m pytest → …
# 勿用裸「uv run pytest」：无 .venv/bin/pytest 时会调用 PATH 上 conda 的 pytest → 旧 SQLAlchemy。
# 覆盖示例：make test PYTEST='python -m pytest'
PYTEST ?= $(shell \
	if command -v uv >/dev/null 2>&1; then echo "uv run --extra dev python -m pytest"; \
	elif [ -x .venv/bin/python ]; then echo ".venv/bin/python -m pytest"; \
	elif [ -x .venv/bin/pytest ]; then echo ".venv/bin/pytest"; \
	else echo pytest; fi)

# 迁移须与项目 SQLAlchemy 2.x 同源；勿运行 PATH 上 conda 的 alembic（会 import 旧版 sqlalchemy）。
ALEMBIC ?= $(shell \
	if command -v uv >/dev/null 2>&1; then echo "uv run python -m alembic"; \
	elif [ -x .venv/bin/python ]; then echo ".venv/bin/python -m alembic"; \
	else echo alembic; fi)

.DEFAULT_GOAL := help
.PHONY: help setup dev mode-native mode-docker mode-status web mcp mcp-proxy-install mcp-verify test test-acceptance lint lint-fix lint-js harness-check doc-harness-config-check verify verify-web verify-entities backup backup-verify backup-install backup-uninstall health clean migrate migrate-fts hooks-install sync-agent-artifacts daemon-start daemon-stop daemon-restart daemon-run daemon-reload daemon-install daemon-uninstall verify-pipeline diagnose-pipeline e2e-verify logs watchdog-start watchdog-install test-regression watchdog-stop watchdog-status stats entity-backfill entity-dedup embedding-backfill detect-contradictions search-eval eval golden-set ops-digest solution-backfill faithfulness-eval calibrate-judge test-llm janitor-run

sync-agent-artifacts: ## 由 agents/shared + agents/manifest.yaml 生成 .claude/.cursor 下 agents、prompts、skills
	python scripts/sync_agent_artifacts.py

help:           ## 显示所有可用命令
	@echo ""
	@echo "  team_memory 命令一览"
	@echo "  ================================="
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-18s %s\n", $$1, $$2}'
	@echo ""

release-9111:   ## 释放 9111 端口（删容器+杀进程+等待）；供 dev/web 内部使用，也可单独执行
	@docker compose rm -fs team-memory-web 2>/dev/null || true
	@docker ps -q --filter "publish=9111" 2>/dev/null | while read cid; do docker rm -f "$$cid" 2>/dev/null; done || true
	@lsof -i :9111 -t 2>/dev/null | xargs kill -9 2>/dev/null || true
	@sleep 1
	@lsof -i :9111 -t 2>/dev/null | xargs kill -9 2>/dev/null || true
	@for i in 1 2 3 4 5; do \
	  lsof -i :9111 >/dev/null 2>&1 || exit 0; \
	  sleep 1; \
	done; \
	echo "  ⚠ 端口 9111 仍被占用，请手动检查: lsof -i :9111"; exit 1

setup:          ## 首次安装：启动 Docker + 安装依赖 + 初始化数据库
	docker compose up -d
	@echo "  Waiting for PostgreSQL to be ready..."
	@until docker compose exec -T postgres pg_isready -U developer -d postgres >/dev/null 2>&1; do sleep 2; done
	@docker compose exec -T postgres psql -U developer -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='team_memory'" | grep -q 1 || \
	  (echo "  Creating database team_memory..." && docker compose exec -T postgres psql -U developer -d postgres -c "CREATE DATABASE team_memory;")
	@if lsof -i :11434 >/dev/null 2>&1; then \
	  echo "  ℹ Port 11434 in use: using host Ollama for embedding (skip Ollama container)."; \
	else \
	  echo "  Starting Ollama container (profile ollama)..."; \
	  docker compose --profile ollama up -d; \
	fi
	pip install -e ".[dev]"
	python -m alembic upgrade head
	@echo ""
	@echo "  ✔ Setup complete!"
	@echo "  Run 'make web' to start the Web UI."
	@echo "  Run 'make mcp' to start the MCP server (requires repo-root .env; see docs/guide/mcp-server.md)."
	@echo "  If Ollama is unavailable, set embedding.provider to openai in config for embedding."
	@echo ""

dev:            ## 启动全部服务（默认使用本机原生 PG :5432 免 Docker；若 TEAM_MEMORY_DB_MODE=docker 则拉起容器）
	@$(MAKE) -s release-9111 || true
	@DB_MODE=$$(grep -E '^TEAM_MEMORY_DB_MODE=' .env 2>/dev/null | cut -d= -f2 | tr -d '"' | tr -d "'" || echo "native"); \
	if [ "$$DB_MODE" = "docker" ]; then \
	  echo "  🐳 [mode=docker] Starting Docker postgres (:5433)..."; \
	  docker compose up -d postgres; \
	else \
	  echo "  ⚡ [mode=native] Using native Homebrew PostgreSQL 16 (:5432, zero Docker overhead)..."; \
	  /opt/homebrew/opt/postgresql@16/bin/pg_isready -h 127.0.0.1 -p 5432 -q 2>/dev/null || brew services start postgresql@16; \
	fi
	uv run python -m team_memory.web.app

mode-native:    ## 切换至本机原生 PostgreSQL (:5432) 免 Docker 模式（并停止 Docker 容器释放内存）
	@PYTHONPATH=src $(PYTHON_BIN) -m team_memory.cli server up --mode native
	@$(MAKE) -s web-restart

mode-docker:    ## 切换至 Docker 容器 PostgreSQL (:5433) 模式
	@PYTHONPATH=src $(PYTHON_BIN) -m team_memory.cli server up --mode docker
	@$(MAKE) -s web-restart

mode-status:    ## 查看当前数据库部署模式 (native :5432 vs docker :5433)
	@PYTHONPATH=src $(PYTHON_BIN) -c "from team_memory.config import load_settings; import os; s=load_settings(); print('TEAM_MEMORY_DB_MODE =', os.environ.get('TEAM_MEMORY_DB_MODE', 'native')); print('database.url        =', s.database.url)"

web:            ## 仅启动 Web 管理界面（默认端口 9111）；自动释放 9111 后启动
	@$(MAKE) -s release-9111 || true
	uv run python -m team_memory.web.app

web-build:      ## 构建 Web v2 前端静态产物至 src/team_memory/web/static/dist/
	@if command -v pnpm >/dev/null 2>&1; then \
	  cd web-ui && pnpm install --frozen-lockfile 2>/dev/null || pnpm install && pnpm build; \
	else \
	  cd web-ui && npm install && npm run build; \
	fi

web-dev:        ## 启动 Web v2 前端 Vite 开发服务器（代理 /api 到 :9111）
	@if command -v pnpm >/dev/null 2>&1; then \
	  cd web-ui && pnpm dev; \
	else \
	  cd web-ui && npm run dev; \
	fi

web-restart:    ## 后台非阻塞重启 Web 管理界面（供 watchdog 自动自愈调用）
	@$(MAKE) -s release-9111 || true
	@set -a && [ -f .env ] && . ./.env || true && set +a; \
	$(PYTHON_BIN) -c "import subprocess, sys; log = open('/tmp/tm-web.log', 'ab'); p = subprocess.Popen([sys.executable, '-m', 'team_memory.web.app'], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True); print(f'  ✔ TM Web restarted in background (PID {p.pid})')"

mcp:            ## 启动 MCP（需仓库根 .env；经 scripts/run_mcp_with_dotenv.sh）
	bash scripts/run_mcp_with_dotenv.sh

mcp-proxy-install: ## 编译并安装 Rust 版极薄 MCP 转发器 (~445KB) 至 ~/.local/bin/tm-mcp-stdio
	cargo build --release --manifest-path adapters/tm-mcp-stdio/Cargo.toml
	@mkdir -p "$(HOME)/.local/bin"
	install -m 0755 adapters/tm-mcp-stdio/target/release/tm-mcp-stdio "$(HOME)/.local/bin/tm-mcp-stdio"
	@echo "  ✔ Installed ~/.local/bin/tm-mcp-stdio ($$(du -h "$(HOME)/.local/bin/tm-mcp-stdio" | cut -f1 | tr -d ' '))"

mcp-verify:     ## 校验 MCP 工具注册（6 个 memory_* 名称与数量）
	$(PYTEST) tests/test_server.py::TestLiteToolRegistration::test_exactly_six_tools tests/test_server.py::TestLiteToolRegistration::test_tool_names -q

test:           ## 运行全部测试（默认 uv / .venv 中的 pytest）
	@case "$(PYTEST)" in \
	  pytest) \
	    if ! python -c "from sqlalchemy.orm import DeclarativeBase" 2>/dev/null; then \
	      echo ""; \
	      echo "  错误: 当前将使用 PATH 上的 pytest，且默认 python 无法导入 SQLAlchemy 2.x（需要 DeclarativeBase）。"; \
	      echo "  你多半在用 conda base 等全局环境，与项目 pyproject 不一致。"; \
	      echo "  请在本仓库根目录任选其一后重试 make verify："; \
	      echo "    uv sync"; \
	      echo "    或  python3 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -e '.[dev]'"; \
	      echo ""; \
	      exit 1; \
	    fi ;; \
	esac
	$(PYTEST) tests/ -v

test-acceptance: ## Run pipeline acceptance tests (Tier 2+3 integration)
	PYTHONPATH=src $(PYTHON_BIN) -m pytest tests/test_pipeline_acceptance.py -v $(OPTS)

test-regression: ## 完整回归测试 (test-acceptance + e2e-verify + verify-pipeline)
	$(MAKE) test-acceptance
	$(MAKE) e2e-verify
	$(MAKE) verify-pipeline

lint:           ## Ruff 代码检查
	ruff check src/

lint-fix:       ## Ruff 代码检查并自动修复
	ruff check src/ --fix

lint-js:        ## Web v2 前端 TypeScript 类型检查
	@if [ -d web-ui/node_modules ]; then \
	  cd web-ui && ./node_modules/.bin/tsc --noEmit; \
	else \
	  echo "  ℹ web-ui/node_modules 未安装，跳过前端类型检查（运行 make web-build 安装并构建）"; \
	fi

doc-harness-config-check:  ## 校验 doc-harness.project.yaml 必填键与引用的文件存在
	python scripts/check_doc_harness_config.py

harness-check:  ## Harness 门禁：import 方向检查 + ruff + lint-js + doc-harness 配置
	python scripts/harness_import_check.py
	$(MAKE) lint
	$(MAKE) lint-js
	$(MAKE) doc-harness-config-check

verify:         ## 标准验收：import 检查 + lint + 全量测试
	@$(MAKE) import-check
	@$(MAKE) lint
	@$(MAKE) test

import-check:   ## 检查所有 daemon 模块可正常 import
	@PYTHONPATH=src $(PYTHON_BIN) scripts/import_check.py

verify-web:     ## Web 验收：lint + lint-js + web测试 + health/stats smoke
	@$(MAKE) -s release-9111 || true
	@$(MAKE) lint
	@$(MAKE) lint-js
	$(PYTEST) tests/test_web.py -v
	@API_KEY=*** \
	echo "  Starting Web for smoke on :9111 ..."; \
	python -m team_memory.web.app >/tmp/tm-web-smoke.log 2>&1 & \
	WEB_PID=$$!; \
	trap "kill $$WEB_PID 2>/dev/null || true" EXIT; \
	for i in 1 2 3 4 5 6 7 8 9 10; do \
	  curl -fsS http://localhost:9111/health >/dev/null 2>&1 && break; \
	  sleep 1; \
	done; \
	TEAM_MEMORY_API_KEY=*** python scripts/smoke/smoke_web_dashboard.py --api-key $$API_KEY --port 9111

verify-entities: ## 验证 L2.5 实体图表（建表 + 规则提取 + 样例数据 + 搜索/图遍历）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	PYTHONPATH=src $(PYTHON_BIN) scripts/verify/verify_entity_graph.py

stats:           ## 搜索质量报告（--days 30 --granularity day）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -m team_memory.daemon.observe.tm_stats $(OPTS)

entity-backfill: ## 全量补抽实体（--model 指定模型，--dry-run 预览，--limit N 限量）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -m team_memory.daemon.backfill.entity_backfill $(OPTS)

entity-dedup:	## 实体去重合并
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -m team_memory.daemon.backfill.entity_dedup $(OPTS)

embedding-backfill:	## 补齐缺失的 experience embedding
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -m team_memory.daemon.backfill.embedding_backfill $(OPTS)

detect-contradictions:\t## 检测矛盾经验对（含 LLM 验证）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -c "import asyncio; from team_memory.services.contradiction_detector import detect_contradictions; from team_memory.config import load_settings; s=load_settings(); llm=getattr(s,'entity_extraction',None); pairs=asyncio.run(detect_contradictions(str(s.database.url), llm_config=llm)); print(f'Found {len(pairs)} contradiction pairs'); [print(f'  {p.exp_a_title[:50]} vs {p.exp_b_title[:50]} ({p.reason}) [LLM:{p.llm_confirmed}]') for p in pairs]"

search-eval:		## 搜索质量评估（precision/recall）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -m team_memory.daemon.quality.search_eval $(OPTS)

golden-set:		## 从 search_logs 自动抽样构建 evals/golden_set.json
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) scripts/build_golden_set.py $(OPTS)

eval:			## 运行 Golden Eval 三组消融评测（Vector vs Hybrid vs Full+Graph）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	PYTHONPATH=src $(PYTHON_BIN) -m team_memory.cli eval $(OPTS)

ops-digest:		## 异常驱动 5 子系统健康巡检（支持 OPTS='--alert-only' / '--weekly'）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	PYTHONPATH=src $(PYTHON_BIN) -m team_memory.cli ops-digest $(OPTS)

faithfulness-eval:\t## Faithfulness 批量评估（RAGAS LLM Judge）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -m team_memory.daemon.quality.faithfulness_batch $(OPTS)

calibrate-judge:	## 运行 20 题裁判校准集（支持 OPTS='--offline-mock' 免 API 零成本校验）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	PYTHONPATH=src $(PYTHON_BIN) scripts/calibrate_judge.py $(OPTS)

test-llm:		## 测试 LLM 连通性（LiteLLM proxy + chat completion）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -m team_memory.daemon.integration.test_llm $(OPTS)

solution-backfill:\t## 补跑无 solution 的 experience（LLM 提取）
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -m team_memory.daemon.backfill.solution_backfill $(OPTS)

migrate:        ## 运行数据库迁移（默认 uv / .venv 内 python -m alembic）
	@case "$(ALEMBIC)" in \
	  alembic) \
	    if ! python -c "from sqlalchemy.orm import DeclarativeBase" 2>/dev/null; then \
	      echo ""; \
	      echo "  错误: 将使用 PATH 上的 alembic，且当前 python 无 SQLAlchemy 2.x。"; \
	      echo "  请在本仓库根目录执行:  uv sync   或   pip install -e .   后重试，或使用:"; \
	      echo "    uv run python -m alembic upgrade head"; \
	      echo ""; \
	      exit 1; \
	    fi ;; \
	esac
	$(ALEMBIC) upgrade head

migrate-fts:    ## 补齐经验表 FTS 字段（存量迁移）；可用 --dry-run 预览
	python scripts/migrate_fts.py

migrate-fts-jieba:  ## 回填技术分词 FTS 向量（支持 OPTS='--dry-run' 预览）；建议先执行 make migrate
	@set -a && [ -f .env ] && source .env || true && set +a; \
	PYTHONPATH=src $(PYTHON_BIN) scripts/migrate_fts_jieba.py $(OPTS)

backup:         ## 备份本机 PostgreSQL + SQLite（含 SHA256 校验与分层保留清理）
	./scripts/backup.sh

backup-verify:  ## 恢复演练：创建临时库导入最新备份并校验核心表非零后自动清理
	./scripts/restore.sh --verify-only

backup-install: ## 安装 macOS launchd 每日 03:30 自动定时备份任务
	@PLIST_SRC=scripts/com.teammemory.backup.plist; \
	PLIST_DST=$(HOME)/Library/LaunchAgents/com.teammemory.backup.plist; \
	REPO_ABS=$$(pwd); \
	mkdir -p "$(HOME)/Library/LaunchAgents"; \
	launchctl unload "$$PLIST_DST" 2>/dev/null || true; \
	sed -e "s|__REPO_ROOT__|$$REPO_ABS|g" "$$PLIST_SRC" > "$$PLIST_DST"; \
	launchctl load "$$PLIST_DST"; \
	echo "  ✔ Scheduled daily backup installed (03:30 via launchd: $$PLIST_DST)"

backup-uninstall: ## 卸载 macOS launchd 自动定时备份任务
	@launchctl unload "$(HOME)/Library/LaunchAgents/com.teammemory.backup.plist" 2>/dev/null || true
	@rm -f "$(HOME)/Library/LaunchAgents/com.teammemory.backup.plist"
	@echo "  ✔ Scheduled daily backup uninstalled from launchd"

health:         ## 一键健康检查（检测所有组件状态）
	./scripts/healthcheck.sh

clean:          ## 清理 Python 缓存文件
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true

hooks-install:  ## 安装 Git hooks（post-commit 自动更新任务）
	cp scripts/post-commit-hook.sh .git/hooks/post-commit
	chmod +x .git/hooks/post-commit
	@echo "  ✔ Git post-commit hook installed."

daemon-start:    ## Start TM Daemon (launchd on macOS if plist exists, background process otherwise)
	@if [ "$$(uname)" = "Darwin" ] && [ -f "$$HOME/Library/LaunchAgents/com.teammemory.daemon.plist" ] && command -v launchctl >/dev/null 2>&1; then \
		UID_NUM=$$(id -u); \
		if launchctl print "gui/$$UID_NUM/com.teammemory.daemon" >/dev/null 2>&1; then \
			launchctl kickstart -k "gui/$$UID_NUM/com.teammemory.daemon"; \
			echo "  ✔ TM Daemon started via launchctl kickstart"; \
		else \
			launchctl bootstrap "gui/$$UID_NUM" "$$HOME/Library/LaunchAgents/com.teammemory.daemon.plist" 2>/dev/null || launchctl load "$$HOME/Library/LaunchAgents/com.teammemory.daemon.plist"; \
			echo "  ✔ TM Daemon started via launchd"; \
		fi; \
	else \
		if [ -f /tmp/tm-daemon.pid ] && kill -0 "$$(cat /tmp/tm-daemon.pid 2>/dev/null)" 2>/dev/null; then \
			echo "  ℹ TM Daemon already running (PID $$(cat /tmp/tm-daemon.pid))"; \
		else \
			set -a && [ -f .env ] && source .env || true && set +a; \
			nohup $(PYTHON_BIN) -m team_memory.daemon > /tmp/tm-daemon.log 2>&1 & echo $$! > /tmp/tm-daemon.pid; \
			echo "  ✔ TM Daemon started in background (PID $$(cat /tmp/tm-daemon.pid))"; \
		fi; \
	fi

daemon-stop:     ## Stop TM Daemon (launchd on macOS if plist exists, background process otherwise)
	@if [ "$$(uname)" = "Darwin" ] && [ -f "$$HOME/Library/LaunchAgents/com.teammemory.daemon.plist" ] && command -v launchctl >/dev/null 2>&1; then \
		launchctl unload "$$HOME/Library/LaunchAgents/com.teammemory.daemon.plist" 2>/dev/null || true; \
	fi; \
	if [ -f /tmp/tm-daemon.pid ]; then \
		PID="$$(cat /tmp/tm-daemon.pid 2>/dev/null)"; \
		if [ -n "$$PID" ] && kill -0 "$$PID" 2>/dev/null; then \
			kill "$$PID" 2>/dev/null || true; \
			for i in 1 2 3 4 5; do \
				kill -0 "$$PID" 2>/dev/null || break; \
				sleep 1; \
			done; \
			kill -9 "$$PID" 2>/dev/null || true; \
		fi; \
		rm -f /tmp/tm-daemon.pid; \
	fi; \
	pkill -f "[t]eam_memory.daemon" 2>/dev/null || true; \
	echo "  ✔ TM Daemon stopped"

daemon-restart:  ## Non-blocking restart of TM Daemon (launchctl kickstart on macOS when loaded)
	@if [ "$$(uname)" = "Darwin" ] && [ -f "$$HOME/Library/LaunchAgents/com.teammemory.daemon.plist" ] && command -v launchctl >/dev/null 2>&1; then \
		UID_NUM=$$(id -u); \
		if launchctl print "gui/$$UID_NUM/com.teammemory.daemon" >/dev/null 2>&1; then \
			launchctl kickstart -k "gui/$$UID_NUM/com.teammemory.daemon"; \
			echo "  ✔ TM Daemon restarted via launchctl kickstart"; \
		else \
			launchctl bootstrap "gui/$$UID_NUM" "$$HOME/Library/LaunchAgents/com.teammemory.daemon.plist" 2>/dev/null || launchctl load "$$HOME/Library/LaunchAgents/com.teammemory.daemon.plist"; \
			echo "  ✔ TM Daemon started via launchd"; \
		fi; \
	else \
		$(MAKE) --no-print-directory daemon-stop; \
		$(MAKE) --no-print-directory daemon-start; \
	fi

watchdog-install: ## Install/update TM Watchdog launchd plist using repo PYTHON_BIN
	@PLIST_SRC=scripts/com.teammemory.watchdog.plist; \
	PLIST_DST=$(HOME)/Library/LaunchAgents/com.teammemory.watchdog.plist; \
	REPO_ABS=$$(pwd); \
	PY_ABS=$$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$(PYTHON_BIN)"); \
	mkdir -p "$(HOME)/Library/LaunchAgents"; \
	launchctl unload "$$PLIST_DST" 2>/dev/null || true; \
	sed -e "s|__PYTHON_PATH__|$$PY_ABS|g" -e "s|__REPO_ROOT__|$$REPO_ABS|g" "$$PLIST_SRC" > "$$PLIST_DST"; \
	launchctl load "$$PLIST_DST"; \
	echo "  ✔ TM Watchdog installed as launchd service (python=$$PY_ABS)"

watchdog-start:  ## Start TM Watchdog (launchd)
	launchctl load ~/Library/LaunchAgents/com.teammemory.watchdog.plist

watchdog-stop:   ## Stop TM Watchdog (launchd)
	launchctl unload ~/Library/LaunchAgents/com.teammemory.watchdog.plist

watchdog-status: ## Check TM Watchdog status
	@launchctl list | grep teammemory.watchdog || echo "Watchdog not running"
	@echo "---"
	@tail -5 /tmp/tm-watchdog.log 2>/dev/null || echo "No watchdog log"

janitor-run:     ## 手动执行记忆与归档质量运维清理（去重、归一化、晋级与淘汰）
	$(PYTHON_BIN) -c "import asyncio; from team_memory.bootstrap import bootstrap; ctx = bootstrap(enable_background=False); res = asyncio.run(ctx.janitor.run_all()); print('Janitor Operations Completed:', list(res.get('operations', {}).keys()))"

daemon-run:      ## Run TM Daemon in foreground (for testing)
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -m team_memory.daemon

daemon-reload:   ## Watch daemon code and auto-restart on change
	@set -a && [ -f .env ] && source .env || true && set +a; \
	$(PYTHON_BIN) -m team_memory.daemon.runtime.reloader $(OPTS)

daemon-install:  ## Install launchd plist (auto-start on login + crash restart)
	@PLIST_SRC=src/team_memory/daemon/com.teammemory.daemon.plist; \
	PLIST_DST=$(HOME)/Library/LaunchAgents/com.teammemory.daemon.plist; \
	REPO_ABS=$$(pwd); \
	PY_ABS=$$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$(PYTHON_BIN)"); \
	launchctl unload "$$PLIST_DST" 2>/dev/null || true; \
	sed -e "s|__PYTHON_PATH__|$$PY_ABS|g" -e "s|__REPO_ROOT__|$$REPO_ABS|g" "$$PLIST_SRC" > "$$PLIST_DST"; \
	launchctl load "$$PLIST_DST" 2>/dev/null || true; \
	echo "  ✔ TM Daemon installed as launchd service (python=$$PY_ABS)"

daemon-uninstall: ## Uninstall launchd plist (stop auto-start)
	launchctl unload ~/Library/LaunchAgents/com.teammemory.daemon.plist 2>/dev/null || true
	rm -f ~/Library/LaunchAgents/com.teammemory.daemon.plist
	@echo "  ✔ TM Daemon uninstalled from launchd"

verify-pipeline: ## 人工验证数据链路（一键检查数据链路）
	./scripts/verify-pipeline.sh

diagnose-pipeline: ## 诊断数据链路详细状态
	$(PYTHON_BIN) scripts/diagnose-pipeline.py $(OPTS)

e2e-verify:     ## 端到端链路验证（模拟 AI 对话，验证全链路）
	./scripts/e2e-verify.sh

logs:             ## 查看/过滤 daemon 日志
	@python scripts/filter-logs.py --tail 50 < /tmp/tm-daemon.log
