# Biostat Research Multi-Agent System

A specialized biostatistics research multi-agent system built on FreePHDLabor framework. This system automates the complete biostatistics research lifecycle from hypothesis generation through statistical analysis to publication-ready manuscripts.

## 🎯 Overview

The Biostat Research Multi-Agent System adapts FreePHDLabor specifically for biostatistics, epidemiology, and genomics research. It provides domain-specific tools and agents for:

- **Statistical Analysis**: T-tests, ANOVA, regression, mixed effects models, power analysis
- **Survival Analysis**: Kaplan-Meier curves, Cox proportional hazards regression, log-rank tests
- **Epidemiology**: Risk ratios, odds ratios, attributable risk, incidence rates, NNT/NNH
- **Genomics**: Differential expression analysis, GWAS, Hardy-Weinberg equilibrium
- **Visualization**: KM curves, forest plots, volcano plots, Manhattan plots, Q-Q plots

## 🏗️ Architecture

### Specialized Agents

1. **IdeationAgent**: Generates biostatistics research ideas
2. **BiostatExperimentationAgent**: Conducts statistical analyses and experiments
3. **WriteupAgent**: Writes biostatistics research papers
4. **ReviewerAgent**: Peer reviews statistical methodology
5. **ProofreadingAgent**: Polishes final manuscripts

### Biostat-Specific Tools

#### StatisticalAnalysisTool
- Independent, paired, and one-sample t-tests
- One-way and two-way ANOVA
- Chi-square tests
- Correlation analysis (Pearson, Spearman)
- Linear and logistic regression
- Mixed effects models
- Power analysis and sample size calculation

#### SurvivalAnalysisTool
- Kaplan-Meier survival estimation
- Cox proportional hazards regression
- Log-rank tests
- Hazard ratios with confidence intervals
- Proportional hazards assumption testing

#### EpidemiologyTool
- Risk ratios (relative risk)
- Odds ratios
- Risk differences
- Incidence rates and rate ratios
- Attributable risk (exposed and population)
- Number needed to treat/harm (NNT/NNH)

#### GenomicsAnalysisTool
- Differential gene expression analysis
- GWAS association testing
- Hardy-Weinberg equilibrium tests
- Allele and genotype frequency calculations
- Multiple testing corrections (FDR, Bonferroni)

#### BiostatVisualizationTool
- Kaplan-Meier survival curves
- Forest plots for meta-analysis
- Volcano plots for differential expression
- Manhattan plots for GWAS
- Q-Q plots for normality testing
- Box plots and violin plots

#### RunBiostatExperimentTool
- Orchestrates complete biostat experiments
- Generates simulated data for various study designs:
  - Randomized controlled trials (RCT)
  - Cohort studies
  - Case-control studies
  - Survival analysis studies
  - Genomics studies
- Performs appropriate analyses
- Creates visualizations
- Compiles comprehensive results

## 🚀 Quick Start

### Installation

The biostat system uses the same environment as FreePHDLabor with additional biostat packages:

```bash
# Activate the FreePHDLabor conda environment
conda activate freephdlabor

# Install biostat-specific packages (if not already installed)
pip install lifelines statsmodels scikit-learn
```

### Basic Usage

```bash
# Run a biostat research project
python launch_biostat_system.py --task "Your biostat research task"

# Example: RCT analysis
python launch_biostat_system.py --task "Design and analyze a randomized controlled trial testing a new hypertension treatment"

# Example: Survival analysis
python launch_biostat_system.py --task "Analyze survival outcomes for cancer patients receiving immunotherapy vs chemotherapy"

# Example: Epidemiology study
python launch_biostat_system.py --task "Investigate the association between smoking and lung cancer using case-control design"

# With specific model
python launch_biostat_system.py --model claude-sonnet-4-5 --task "Conduct GWAS analysis for diabetes"

# Resume previous research
python launch_biostat_system.py --resume results/biostat_20250501_143022/
```

### Configuration

The biostat system uses the same `.llm_config.yaml` as FreePHDLabor. You can configure models for different components:

```yaml
main_agents:
  model: claude-sonnet-4-5
  budget_tokens: 16384

run_experiment_tool:
  code_model: gpt-5
  feedback_model: gpt-5
  reasoning_effort: high
```

## 📋 Example Research Tasks

### 1. Clinical Trial Analysis (RCT)

```bash
python launch_biostat_system.py --task "Design and execute a comprehensive biostatistics research project analyzing the effect of a new treatment on patient survival outcomes.

Study Design: Randomized controlled trial (RCT) with 200 patients (100 treatment, 100 control).

Research Objectives:
(1) Generate a research idea for evaluating treatment efficacy using survival analysis
(2) Simulate realistic survival data with appropriate hazard ratio and censoring
(3) Perform Kaplan-Meier survival curve estimation and log-rank test
(4) Conduct Cox proportional hazards regression adjusting for age and disease stage
(5) Calculate hazard ratios with 95% confidence intervals
(6) Perform power analysis to validate sample size
(7) Create publication-quality Kaplan-Meier curves and forest plots
(8) Write a complete biostatistics research paper with methods, results, and interpretation"
```

### 2. Epidemiological Study

```bash
python launch_biostat_system.py --task "Investigate the association between air pollution exposure and respiratory disease using a cohort study design.

Research Objectives:
(1) Generate cohort study data with realistic exposure and outcome distributions
(2) Calculate risk ratios and rate ratios
(3) Perform logistic regression adjusting for confounders (age, smoking, SES)
(4) Calculate attributable risk and population attributable risk
(5) Assess dose-response relationships
(6) Create appropriate visualizations
(7) Write a comprehensive epidemiology research paper"
```

### 3. Genomics Analysis

```bash
python launch_biostat_system.py --task "Conduct differential gene expression analysis comparing cancer vs normal tissue.

Research Objectives:
(1) Generate gene expression data for 100 genes across 50 samples
(2) Perform differential expression analysis with FDR correction
(3) Create volcano plots and heatmaps
(4) Identify significantly differentially expressed genes
(5) Interpret biological significance
(6) Write a genomics research paper with findings"
```

### 4. Meta-Analysis

```bash
python launch_biostat_system.py --task "Conduct a meta-analysis of randomized controlled trials testing the effectiveness of statins for cardiovascular disease prevention.

Research Objectives:
(1) Synthesize results from multiple RCTs
(2) Calculate pooled risk ratios and confidence intervals
(3) Assess heterogeneity (I² statistic, Q-test)
(4) Create forest plots
(5) Perform sensitivity analyses
(6) Write a meta-analysis research paper"
```

## 🔧 Testing

Test the biostat tools to ensure they work correctly:

```bash
# Run comprehensive test suite
python test_biostat_tools.py
```

The test suite validates:
- ✅ Statistical analysis tools (t-tests, ANOVA, regression, power analysis)
- ✅ Survival analysis tools (Kaplan-Meier, Cox regression, log-rank test)
- ✅ Epidemiology tools (risk ratios, odds ratios, NNT)
- ✅ Genomics tools (differential expression, GWAS, HWE)
- ✅ Visualization tools (KM curves, forest plots, volcano plots)
- ✅ Experiment orchestration tools

## 📚 Tool Usage Examples

### Statistical Analysis Tool

```python
from freephdlabor.toolkits.biostat import StatisticalAnalysisTool

tool = StatisticalAnalysisTool()

# Perform independent t-test
result = tool.forward(
    analysis_type='ttest_ind',
    data_path='treatment_data.csv',
    parameters=json.dumps({
        'group1_col': 'treatment_group',
        'group2_col': 'control_group'
    })
)

# Perform power analysis
result = tool.forward(
    analysis_type='power_analysis',
    parameters=json.dumps({
        'effect_size': 0.5,
        'alpha': 0.05,
        'power': 0.8
    })
)
```

### Survival Analysis Tool

```python
from freephdlabor.toolkits.biostat import SurvivalAnalysisTool

tool = SurvivalAnalysisTool()

# Kaplan-Meier curves
result = tool.forward(
    analysis_type='kaplan_meier',
    data_path='survival_data.csv',
    parameters=json.dumps({
        'time_col': 'time',
        'event_col': 'event',
        'group_col': 'treatment'
    })
)

# Cox regression
result = tool.forward(
    analysis_type='cox_regression',
    data_path='survival_data.csv',
    parameters=json.dumps({
        'time_col': 'time',
        'event_col': 'event',
        'covariates': ['treatment', 'age', 'stage']
    })
)
```

### Epidemiology Tool

```python
from freephdlabor.toolkits.biostat import EpidemiologyTool

tool = EpidemiologyTool()

# Calculate risk ratio from 2x2 table
result = tool.forward(
    analysis_type='risk_ratio',
    parameters=json.dumps({
        'a': 40,  # exposed, diseased
        'b': 60,  # exposed, not diseased
        'c': 20,  # not exposed, diseased
        'd': 80   # not exposed, not diseased
    })
)

# Calculate NNT
result = tool.forward(
    analysis_type='nnt_nnh',
    parameters=json.dumps({
        'a': 10, 'b': 90, 'c': 20, 'd': 80
    })
)
```

## 🎓 Best Practices

### Study Design
- Always perform power analysis to determine adequate sample size
- Consider potential confounders and effect modifiers
- Check statistical assumptions before applying tests
- Use appropriate multiple testing corrections for high-dimensional data

### Statistical Analysis
- Report both point estimates and confidence intervals
- Calculate and report effect sizes (Cohen's d, hazard ratios, etc.)
- Check assumptions (normality, proportional hazards, etc.)
- Use robust methods when assumptions are violated

### Interpretation
- Distinguish between statistical and clinical significance
- Consider the context and practical importance of findings
- Discuss limitations and potential biases
- Make evidence-based recommendations

### Reporting
- Follow CONSORT guidelines for RCTs
- Follow STROBE guidelines for observational studies
- Report all relevant statistical details
- Include appropriate visualizations
- Make data and code available for reproducibility

## 🔬 Advanced Features

### Custom Study Designs

Create custom study designs by modifying the `RunBiostatExperimentTool`:

```python
# In your research idea JSON
{
    "Name": "Custom Study",
    "Study_Design": "crossover",  # Custom design
    "Sample_Size": 50,
    "Primary_Analysis": "paired_t_test",
    "Parameters": {
        "washout_period": 30,
        "treatment_effect": 0.5
    }
}
```

### Integration with Real Data

```python
# Use real data instead of simulated
{
    "Name": "Real Data Analysis",
    "Study_Design": "cohort",
    "Data_Source": "/path/to/real_data.csv",
    "Primary_Analysis": "cox_regression",
    "Parameters": {
        "covariates": ["age", "sex", "treatment", "comorbidity"]
    }
}
```

### Planning and Interruption

```bash
# Enable planning for complex analyses
python launch_biostat_system.py --enable-planning --task "Complex multi-arm trial"

# Enable interruption for human-in-the-loop
python launch_biostat_system.py --callback-host 0.0.0.0 --callback-port 5001 --task "..."
# Then connect: nc <host> 5001
```

## 📊 Output Structure

Each biostat research run creates a workspace:

```
results/biostat_TIMESTAMP/
├── biostat_experimentation_agent/
│   ├── study_data.csv              # Generated or loaded data
│   ├── experiment_results.json     # Statistical results
│   ├── kaplan_meier.png            # KM curves
│   ├── forest_plot.png             # Forest plots
│   └── volcano_plot.png            # Volcano plots
├── writeup_agent/
│   ├── paper.tex                   # LaTeX manuscript
│   └── paper.pdf                   # Compiled PDF
├── reviewer_agent/
│   └── review.txt                  # Peer review feedback
└── agent_llm_calls.jsonl           # LLM call logs
```

## 🤝 Contributing

To add new biostat tools or analyses:

1. Create new tool in `freephdlabor/toolkits/biostat/`
2. Follow the `Tool` interface from `smolagents`
3. Add tool to `BiostatExperimentationAgent`
4. Add tests to `test_biostat_tools.py`
5. Update documentation

## 📖 References

### Statistical Methods
- **Survival Analysis**: Kleinbaum, D. G., & Klein, M. (2012). Survival analysis: a self-learning text.
- **Epidemiology**: Rothman, K. J., Greenland, S., & Lash, T. L. (2008). Modern epidemiology.
- **Biostatistics**: Rosner, B. (2015). Fundamentals of biostatistics.

### Software
- **statsmodels**: Statistical models and tests in Python
- **lifelines**: Survival analysis in Python
- **scipy.stats**: Statistical functions
- **scikit-learn**: Machine learning and data analysis

## 📄 License

MIT License - same as FreePHDLabor

## 🙏 Acknowledgments

Built on:
- **FreePHDLabor**: Multi-agent research automation framework
- **smolagents**: Agent orchestration framework by Hugging Face
- **statsmodels**, **lifelines**, **scipy**: Statistical computing libraries

## 📞 Support

For questions or issues:
- Open an issue on GitHub
- Refer to FreePHDLabor documentation for general framework usage
- Check test suite for usage examples

---

**Ready to automate your biostatistics research? Let's get started!** 🚀
