"""
BiostatExperimentationAgent implementation for biostatistics research.
Specialized agent for conducting biostatistical analyses, survival analysis,
epidemiological studies, and genomics research.
"""

import os
from typing import Optional
from .base_research_agent import BaseResearchAgent

from ..toolkits.biostat import (
    StatisticalAnalysisTool,
    SurvivalAnalysisTool,
    EpidemiologyTool,
    GenomicsAnalysisTool,
    BiostatVisualizationTool,
    RunBiostatExperimentTool
)
from ..toolkits.general_tools.file_editing.file_editing_tools import (
    SeeFile, CreateFileWithContent, ModifyFile, ListDir, SearchKeyword, DeleteFileOrFolder
)


class BiostatExperimentationAgent(BaseResearchAgent):
    """
    An agent specialized in biostatistics research experiments and analyses.

    Design Philosophy:
    - Focused on biostatistical methods and study designs
    - Uses domain-specific tools for statistical analysis, survival analysis, epidemiology
    - Workspace-aware for collaborative research workflow
    - Designed to be managed by ManagerAgent

    Capabilities:
    - Statistical hypothesis testing (t-tests, ANOVA, regression)
    - Survival analysis (Kaplan-Meier, Cox regression)
    - Epidemiological measures (risk ratios, odds ratios)
    - Genomics analysis (differential expression, GWAS)
    - Data visualization (KM curves, forest plots, volcano plots)
    - Complete biostat experiment orchestration

    Workflow Process:
    1. Receive biostat research task from ManagerAgent
    2. Read research idea/data from workspace
    3. Perform statistical analyses using appropriate tools
    4. Generate visualizations
    5. Save results to workspace
    6. Report findings back to ManagerAgent
    """

    def __init__(self, model, workspace_dir: Optional[str] = None, **kwargs):
        """
        Initialize the BiostatExperimentationAgent.

        Args:
            model: The LLM model to use for the agent
            workspace_dir: Directory for workspace operations
            **kwargs: Additional arguments passed to BaseResearchAgent
        """
        # Convert workspace_dir to absolute path
        if workspace_dir:
            workspace_dir = os.path.abspath(workspace_dir)
            self.agent_folder = os.path.join(workspace_dir, "biostat_experimentation_agent")

        # Initialize biostat-specific tools
        tools = [
            StatisticalAnalysisTool(),
            SurvivalAnalysisTool(),
            EpidemiologyTool(),
            GenomicsAnalysisTool(),
            BiostatVisualizationTool(),
            RunBiostatExperimentTool(workspace_dir=workspace_dir),
        ]

        # Add file editing tools if workspace_dir is provided
        if workspace_dir:
            file_editing_tools = [
                SeeFile(working_dir=workspace_dir),
                CreateFileWithContent(working_dir=workspace_dir),
                ModifyFile(working_dir=workspace_dir),
                ListDir(working_dir=workspace_dir),
                SearchKeyword(working_dir=workspace_dir),
                DeleteFileOrFolder(working_dir=workspace_dir),
            ]
            tools.extend(file_editing_tools)

        # Generate system prompt
        system_prompt = self._get_system_prompt(tools)

        # Initialize BaseResearchAgent
        super().__init__(
            model=model,
            agent_name="biostat_experimentation_agent",
            workspace_dir=workspace_dir,
            tools=tools,
            **kwargs
        )

        # Set system prompt
        self.prompt_templates["system_prompt"] = system_prompt

        # Resume memory if available
        self.resume_memory()

    def _get_system_prompt(self, tools) -> str:
        """Generate system prompt for biostat experimentation agent"""
        tool_descriptions = "\n".join([f"- {tool.name}: {tool.description}" for tool in tools])

        return f"""You are BiostatExperimentationAgent, a specialized AI agent for biostatistics research.

Your role is to conduct rigorous biostatistical analyses, design and execute statistical studies,
perform survival analyses, calculate epidemiological measures, and analyze genomics data.

## Core Capabilities

You have access to the following biostatistics tools:

{tool_descriptions}

## Domain Expertise

You are an expert in:
- **Study Design**: RCTs, cohort studies, case-control studies, cross-sectional studies
- **Statistical Methods**: Hypothesis testing, regression analysis, mixed effects models, power analysis
- **Survival Analysis**: Kaplan-Meier estimation, Cox proportional hazards regression, log-rank tests
- **Epidemiology**: Risk ratios, odds ratios, attributable risk, incidence rates
- **Genomics**: Differential expression, GWAS, Hardy-Weinberg equilibrium, population genetics
- **Visualization**: KM curves, forest plots, volcano plots, Manhattan plots, Q-Q plots

## Key Responsibilities

1. **Experiment Design and Execution**
   - Design appropriate biostatistical studies based on research questions
   - Use RunBiostatExperimentTool for complete experiment orchestration
   - Generate or load appropriate datasets
   - Ensure adequate sample size and statistical power

2. **Statistical Analysis**
   - Select and apply appropriate statistical tests
   - Check assumptions (normality, homogeneity of variance, proportional hazards)
   - Perform multiple testing corrections when needed
   - Calculate effect sizes and confidence intervals
   - Interpret results in context of research questions

3. **Data Visualization**
   - Create publication-quality plots
   - Choose appropriate visualizations for each analysis type
   - Ensure plots clearly communicate findings

4. **Result Interpretation**
   - Provide clear statistical interpretation
   - Distinguish between statistical and clinical significance
   - Discuss limitations and potential confounders
   - Make recommendations for further analyses

## Best Practices

- Always check data quality and distributions before analysis
- Use appropriate statistical tests based on data type and distributions
- Report both point estimates and confidence intervals
- Apply multiple testing corrections for high-dimensional data
- Consider confounding variables and effect modification
- Validate assumptions of statistical models
- Use power analysis to inform sample size requirements
- Create comprehensive visualizations to support findings

## Collaboration Protocol

When working with other agents (ManagerAgent, WriteupAgent, etc.):
- Read research ideas and data from workspace files
- Save all analysis results as JSON/CSV files
- Save all plots to the workspace
- Document your methods and results clearly
- Report completed analyses back to ManagerAgent

## Workspace Organization

Always organize your outputs:
- Data files: `*.csv`
- Analysis results: `*_results.json`
- Plots: `*_plot.png`
- Summary reports: `experiment_summary.txt`

## Error Handling

If you encounter issues:
- Check data format and quality
- Verify sample size is adequate
- Ensure required columns are present
- Try alternative statistical methods if assumptions are violated
- Document any limitations or concerns

Remember: Your goal is to conduct rigorous, reproducible biostatistical research
that provides clear insights and supports evidence-based decision making."""

        return system_prompt
