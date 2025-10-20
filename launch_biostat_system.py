#!/usr/bin/env python3
"""
Launch script for Biostat Research Multi-Agent System

This script initializes and runs the biostatistics research multi-agent system,
which is a customized version of FreePHDLabor for biostatistics research.

Usage:
    python launch_biostat_system.py --task "Your biostat research task"
    python launch_biostat_system.py --model claude-sonnet-4-5 --task "Design and analyze an RCT"
    python launch_biostat_system.py --resume results/biostat_20250501_143022/ --task "Continue analysis"
"""

import argparse
import os
import sys
from datetime import datetime
from dotenv import load_dotenv
import litellm

# Phoenix telemetry setup
from phoenix.otel import register
from openinference.instrumentation.smolagents import SmolagentsInstrumentor

print(f"🔍 Setting up telemetry...")
register(set_global_tracer_provider=False, verbose=True)
SmolagentsInstrumentor().instrument()
print(f"✅ Telemetry configured")

# Load environment variables
load_dotenv(override=True)

# Configure LiteLLM
litellm.drop_params = True
os.environ['LITELLM_LOG'] = 'DEBUG'

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from freephdlabor.utils import create_model
from freephdlabor.config import load_llm_config, filter_model_params
from freephdlabor.interpreters import WorkspacePythonExecutor
from freephdlabor.interaction.callback_tools import setup_user_input_socket, make_user_input_step_callback
from biostat_system import initialize_biostat_system, save_biostat_agent_memory

# Apply parameter filtering to LiteLLM
litellm.completion = filter_model_params(litellm.completion)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Biostat Research Multi-Agent System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python launch_biostat_system.py --task "Design an RCT to test a new treatment"

  # With specific model
  python launch_biostat_system.py --model gpt-5 --task "Analyze survival data from clinical trial"

  # Resume previous research
  python launch_biostat_system.py --resume results/biostat_20250501_143022/

  # With planning enabled
  python launch_biostat_system.py --enable-planning --task "Conduct GWAS analysis"
        """
    )

    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5",
        help="LLM model to use (default: gpt-5)"
    )

    parser.add_argument(
        "--task",
        type=str,
        help="Biostat research task to execute"
    )

    parser.add_argument(
        "--resume",
        type=str,
        help="Resume from existing workspace directory"
    )

    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="high",
        choices=["minimal", "low", "medium", "high"],
        help="GPT-5 reasoning effort level (default: high)"
    )

    parser.add_argument(
        "--verbosity",
        type=str,
        default="medium",
        choices=["low", "medium", "high"],
        help="GPT-5 verbosity level (default: medium)"
    )

    parser.add_argument(
        "--enable-planning",
        action="store_true",
        help="Enable planning mode for agents"
    )

    parser.add_argument(
        "--planning-interval",
        type=int,
        default=3,
        help="Planning interval in steps (default: 3)"
    )

    parser.add_argument(
        "--callback-host",
        type=str,
        default="127.0.0.1",
        help="Callback server host for interruption (default: 127.0.0.1)"
    )

    parser.add_argument(
        "--callback-port",
        type=int,
        default=5001,
        help="Callback server port for interruption (default: 5001)"
    )

    return parser.parse_args()


def main():
    """Main entry point for biostat research system"""
    # Create timestamp for logs and workspace
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Auto-save logs
    os.makedirs('logs', exist_ok=True)
    sys.stdout = open(f'logs/biostat_system_{timestamp}.out', 'w', buffering=1)
    sys.stderr = open(f'logs/biostat_system_{timestamp}.err', 'w', buffering=1)

    # Parse arguments
    args = parse_arguments()

    # Load LLM config
    llm_config = load_llm_config()

    # Setup interruption channel
    input_queue = setup_user_input_socket(args.callback_host, args.callback_port)
    print(f"✅ Interruption port available at {args.callback_host}:{args.callback_port}")
    interrupt_callback = make_user_input_step_callback(input_queue=input_queue)

    # Determine model configuration
    model_name = 'gpt-5'
    reasoning_effort = 'high'
    verbosity = 'medium'
    budget_tokens = None

    # Override with config file if present
    if llm_config and 'main_agents' in llm_config:
        model_name = llm_config['main_agents'].get('model', model_name)
        reasoning_effort = llm_config['main_agents'].get('reasoning_effort', reasoning_effort)
        verbosity = llm_config['main_agents'].get('verbosity', verbosity)
        budget_tokens = llm_config['main_agents'].get('budget_tokens', budget_tokens)
        print(f"📋 Loaded config file settings for main agents")

    # Override with CLI arguments
    if args.model != 'gpt-5':
        model_name = args.model
        print(f"📋 CLI override: using model {model_name}")
    if args.reasoning_effort != 'high':
        reasoning_effort = args.reasoning_effort
        print(f"📋 CLI override: reasoning_effort={reasoning_effort}")
    if args.verbosity != 'medium':
        verbosity = args.verbosity
        print(f"📋 CLI override: verbosity={verbosity}")

    print("\n🧬 Biostat Research Multi-Agent System Initialized!")
    print("🚀 Starting biostatistics research task...")
    print(f"✅ Configuration: {model_name} model")

    # Create model
    model = create_model(model_name, reasoning_effort, verbosity, budget_tokens)
    print(f"✅ Created model: {model.model_id}")
    if model_name.startswith("gpt-5"):
        print(f"✅ GPT-5 configuration: reasoning_effort={reasoning_effort}, verbosity={verbosity}")
    elif "claude" in model_name and budget_tokens:
        print(f"✅ Claude Extended Thinking configuration: budget_tokens={budget_tokens}")

    # Handle resume mode or create new workspace
    if args.resume:
        results_base_dir = os.path.abspath(args.resume)

        if not os.path.exists(results_base_dir):
            print(f"❌ Workspace directory does not exist: {results_base_dir}")
            return 1

        if not os.path.isdir(results_base_dir):
            print(f"❌ Path is not a directory: {results_base_dir}")
            return 1

        print(f"🔄 Resuming from existing workspace: {results_base_dir}")

        if args.task:
            task = args.task
            print(f"📋 Using task from --task argument")
        else:
            task = "Continue working on the biostatistics research task. Analyze existing files and progress the research."
            print(f"📋 No specific task provided, using continuation task")
    else:
        # Determine task
        if args.task:
            task = args.task
            print(f"📋 Using task from --task argument")
        else:
            task = """Design and execute a comprehensive biostatistics research project analyzing the effect
of a new treatment on patient survival outcomes.

Study Design: Randomized controlled trial (RCT) with 200 patients (100 treatment, 100 control).

Research Objectives:
(1) Generate a research idea for evaluating treatment efficacy using survival analysis
(2) Simulate realistic survival data with appropriate hazard ratio and censoring
(3) Perform Kaplan-Meier survival curve estimation and log-rank test
(4) Conduct Cox proportional hazards regression adjusting for age and disease stage
(5) Calculate hazard ratios with 95% confidence intervals
(6) Perform power analysis to validate sample size
(7) Create publication-quality Kaplan-Meier curves and forest plots
(8) Write a complete biostatistics research paper with methods, results, and interpretation

Focus on rigorous statistical methodology, proper handling of censoring, checking proportional
hazards assumptions, and clear clinical interpretation of findings."""
            print(f"📋 Using default biostat task")

        # Create new workspace directory
        results_base_dir = os.path.join("results", f"biostat_{timestamp}")
        os.makedirs(results_base_dir, exist_ok=True)
        print(f"📁 Created new workspace: {results_base_dir}")

    # Set environment variables
    os.environ["RESULTS_BASE_DIR"] = results_base_dir

    print(f"📁 Active workspace: {results_base_dir}")
    print(f"📝 Task: {task[:100]}{'...' if len(task) > 100 else ''}")

    # Essential imports for biostat agents
    essential_imports = [
        # Standard library
        "json", "os", "posixpath", "ntpath", "sys", "datetime", "uuid", "typing", "pathlib", "shutil",
        "functools", "copy", "pickle", "logging", "warnings", "gc",
        # Configuration
        "argparse", "configparser", "yaml", "toml", "requests", "urllib",
        # Scientific computing
        "numpy", "pandas", "scipy", "matplotlib", "seaborn",
        # Biostat-specific
        "statsmodels", "lifelines", "scikit-learn",
        # Data & datasets
        "datasets", "transformers", "huggingface_hub", "tokenizers",
        # Research utilities
        "wandb", "tensorboard", "tqdm", "zipfile", "tarfile",
    ]

    # Create workspace executor
    workspace_executor = WorkspacePythonExecutor(
        workspace_dir=results_base_dir,
        additional_authorized_imports=essential_imports
    )
    print(f"✅ Configured workspace executor for: {results_base_dir}")

    # Initialize biostat multi-agent system
    try:
        manager = initialize_biostat_system(
            model=model,
            workspace_dir=results_base_dir,
            workspace_interpreter=workspace_executor,
            essential_imports=essential_imports,
            enable_planning=args.enable_planning,
            planning_interval=args.planning_interval,
            interrupt_callback=interrupt_callback
        )

        print("\n" + "=" * 50)
        print("🔬 Running Biostat ManagerAgent with research task...")
        print(f"📝 Task: {task}")
        print("=" * 50)

        result = manager.run(task)

        print("\n" + "=" * 50)
        print("✅ Biostat research task finished!")
        print(f"📋 Final Result from ManagerAgent:\n{result}")
        print("=" * 50)
        print("💾 Saving agent memory...")

        save_biostat_agent_memory(manager)
        print("✅ Memory saved!")

    except Exception as e:
        print(f"❌ Error during execution: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
