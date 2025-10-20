"""
Biostat Research Multi-Agent System Initialization

This module provides initialization functions for the biostatistics research
multi-agent system, which is a customized version of FreePHDLabor for biostat research.
"""

from freephdlabor.agents.manager_agent import ManagerAgent
from freephdlabor.agents.ideation_agent import IdeationAgent
from freephdlabor.agents.biostat_experimentation_agent import BiostatExperimentationAgent
from freephdlabor.agents.writeup_agent import WriteupAgent
from freephdlabor.agents.reviewer_agent import ReviewerAgent
from freephdlabor.agents.proofreading_agent import ProofreadingAgent


def initialize_biostat_system(
    model,
    workspace_dir,
    workspace_interpreter,
    essential_imports,
    enable_planning=False,
    planning_interval=3,
    interrupt_callback=None
):
    """
    Initialize the biostatistics multi-agent research system.

    This system is customized for biostatistics research including:
    - Statistical analysis (t-tests, ANOVA, regression, mixed models)
    - Survival analysis (Kaplan-Meier, Cox regression)
    - Epidemiological studies (risk ratios, odds ratios)
    - Genomics analysis (differential expression, GWAS)
    - Data visualization (KM curves, forest plots, volcano plots)

    Args:
        model: The LLM model instance
        workspace_dir: Directory where all agents will operate
        workspace_interpreter: Custom interpreter that runs code in workspace
        essential_imports: List of authorized Python imports
        enable_planning: Enable planning feature for research agents
        planning_interval: Interval for planning steps (e.g., 3 = replan every 3 steps)
        interrupt_callback: Callback for user interruption

    Returns:
        ManagerAgent: Configured with biostat-specialized agents
    """
    print("🔧 Initializing Biostat Research Multi-Agent System...")

    # Determine planning configuration
    planning_config = {}
    if enable_planning:
        planning_config = {"planning_interval": planning_interval}
        print(f"📋 Planning enabled: agents will replan every {planning_interval} steps")

    # Create IdeationAgent (reuse from base system - works for all scientific domains)
    ideation_agent = IdeationAgent(
        model=model,
        workspace_dir=workspace_dir,
        name="ideation_agent",
        description="A specialist agent for generating, refining, and evaluating biostatistics research ideas.",
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback] if interrupt_callback else [],
        **planning_config
    )
    print("✅ IdeationAgent initialized")

    # Create BiostatExperimentationAgent (custom for biostat)
    biostat_experimentation_agent = BiostatExperimentationAgent(
        model=model,
        workspace_dir=workspace_dir,
        name="biostat_experimentation_agent",
        description=(
            "A specialist agent for biostatistics research experiments including: "
            "statistical analysis (t-tests, ANOVA, regression, mixed models), "
            "survival analysis (Kaplan-Meier, Cox regression, log-rank tests), "
            "epidemiological measures (risk ratios, odds ratios, attributable risk), "
            "genomics analysis (differential expression, GWAS, HWE tests), "
            "and biostat visualizations (KM curves, forest plots, volcano plots, Manhattan plots)."
        ),
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback] if interrupt_callback else [],
        **planning_config
    )
    print("✅ BiostatExperimentationAgent initialized")

    # Create WriteupAgent (reuse from base system - works for all scientific papers)
    writeup_agent = WriteupAgent(
        model=model,
        workspace_dir=workspace_dir,
        name="writeup_agent",
        description="A specialized agent for writing biostatistics research papers in LaTeX format.",
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback] if interrupt_callback else [],
        **planning_config
    )
    print("✅ WriteupAgent initialized")

    # Create ReviewerAgent (reuse from base system)
    reviewer_agent = ReviewerAgent(
        model=model,
        workspace_dir=workspace_dir,
        name="reviewer_agent",
        description="A specialist agent for peer-reviewing biostatistics research papers.",
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback] if interrupt_callback else [],
        **planning_config
    )
    print("✅ ReviewerAgent initialized")

    # Create ProofreadingAgent (reuse from base system)
    proofreading_agent = ProofreadingAgent(
        model=model,
        workspace_dir=workspace_dir,
        name="proofreading_agent",
        description="A specialist agent for proofreading biostatistics research papers.",
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback] if interrupt_callback else [],
        **planning_config
    )
    print("✅ ProofreadingAgent initialized")

    # Create ManagerAgent with biostat-specialized agents
    managed_agents = [
        ideation_agent,
        biostat_experimentation_agent,
        writeup_agent,
        reviewer_agent,
        proofreading_agent
    ]

    manager = ManagerAgent(
        model=model,
        interpreter=workspace_interpreter,
        workspace_dir=workspace_dir,
        managed_agents=managed_agents,
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback] if interrupt_callback else [],
    )
    print("✅ ManagerAgent initialized with biostat specialist agents")
    print("\n🎯 Biostat Research Multi-Agent System ready!")
    print("   - IdeationAgent: Generate biostat research ideas")
    print("   - BiostatExperimentationAgent: Statistical analysis, survival analysis, epidemiology, genomics")
    print("   - WriteupAgent: Write biostat research papers")
    print("   - ReviewerAgent: Peer review papers")
    print("   - ProofreadingAgent: Proofread and polish papers")

    return manager


def save_biostat_agent_memory(manager):
    """Save memory for all biostat agents"""
    manager.save_memory()
    if hasattr(manager, 'managed_agents') and isinstance(manager.managed_agents, dict):
        for agent_name, agent in manager.managed_agents.items():
            agent.save_memory()
