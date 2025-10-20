"""
Run Biostat Experiment Tool

This tool orchestrates complete biostatistics research experiments based on
research ideas, including data generation/loading, analysis, and result compilation.
"""

from smolagents import Tool
import json
import os
import tempfile
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional


class RunBiostatExperimentTool(Tool):
    """
    Orchestrates complete biostatistics experiments from research ideas.
    Generates or loads data, performs analyses, creates visualizations,
    and compiles results.
    """

    name: str = "RunBiostatExperimentTool"
    description: str = (
        "Orchestrates complete biostatistics research experiments. "
        "Takes a research idea in JSON format describing the study design, "
        "generates or loads appropriate data, performs statistical analyses, "
        "creates visualizations, and returns comprehensive results. "
        "Supports various study designs: clinical trials, observational studies, "
        "survival analysis, genomics studies, epidemiological investigations."
    )

    inputs = {
        "idea_json": {
            "type": "string",
            "description": (
                "JSON string with research idea containing: "
                "'Name', 'Title', 'Study_Design' (e.g., 'RCT', 'cohort', 'case-control', 'survival'), "
                "'Sample_Size', 'Primary_Analysis' (e.g., 't-test', 'ANOVA', 'Cox regression'), "
                "'Data_Source' (optional, path to existing data or 'simulated'), "
                "'Parameters' (study-specific parameters like effect size, follow-up time)"
            )
        },
        "workspace_dir": {
            "type": "string",
            "description": "Directory to save experiment results",
            "nullable": True
        }
    }

    output_type = "string"

    def __init__(self, workspace_dir=None):
        """Initialize the tool with optional workspace directory"""
        super().__init__()
        self.workspace_dir = workspace_dir

    def forward(
        self,
        idea_json: str,
        workspace_dir: Optional[str] = None
    ) -> str:
        """
        Execute a biostatistics research experiment.

        Args:
            idea_json: JSON string with research idea
            workspace_dir: Directory for results

        Returns:
            JSON string with experiment results
        """
        try:
            # Parse research idea
            idea = json.loads(idea_json)

            # Determine workspace
            if workspace_dir:
                work_dir = workspace_dir
            elif self.workspace_dir:
                work_dir = self.workspace_dir
            else:
                work_dir = tempfile.mkdtemp(prefix='biostat_experiment_')

            os.makedirs(work_dir, exist_ok=True)

            # Extract study parameters
            study_design = idea.get('Study_Design', 'RCT')
            sample_size = idea.get('Sample_Size', 100)
            primary_analysis = idea.get('Primary_Analysis', 't-test')
            data_source = idea.get('Data_Source', 'simulated')
            parameters = idea.get('Parameters', {})

            # Step 1: Generate or load data
            if data_source == 'simulated' or not os.path.exists(data_source):
                data_path = self._generate_data(
                    work_dir, study_design, sample_size, parameters
                )
            else:
                data_path = data_source

            # Step 2: Perform primary analysis
            analysis_results = self._perform_analysis(
                data_path, primary_analysis, parameters
            )

            # Step 3: Perform secondary/exploratory analyses
            secondary_results = self._perform_secondary_analyses(
                data_path, study_design, parameters
            )

            # Step 4: Create visualizations
            plots = self._create_visualizations(
                data_path, work_dir, study_design, primary_analysis
            )

            # Step 5: Compile results
            results = {
                "experiment_name": idea.get('Name', 'Biostat Experiment'),
                "title": idea.get('Title', ''),
                "study_design": study_design,
                "sample_size": sample_size,
                "data_path": data_path,
                "primary_analysis": analysis_results,
                "secondary_analyses": secondary_results,
                "visualizations": plots,
                "workspace_directory": work_dir,
                "summary": self._generate_summary(
                    idea, analysis_results, secondary_results
                )
            }

            # Save results
            results_path = os.path.join(work_dir, 'experiment_results.json')
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)

            return json.dumps(results, indent=2)

        except Exception as e:
            import traceback
            return json.dumps({
                "error": str(e),
                "traceback": traceback.format_exc()
            })

    def _generate_data(
        self,
        work_dir: str,
        study_design: str,
        sample_size: int,
        parameters: Dict[str, Any]
    ) -> str:
        """Generate simulated data based on study design"""
        np.random.seed(parameters.get('random_seed', 42))

        if study_design.lower() in ['rct', 'clinical_trial']:
            # Randomized controlled trial data
            df = self._generate_rct_data(sample_size, parameters)
        elif study_design.lower() in ['cohort', 'observational']:
            # Cohort study data
            df = self._generate_cohort_data(sample_size, parameters)
        elif study_design.lower() == 'survival':
            # Survival analysis data
            df = self._generate_survival_data(sample_size, parameters)
        elif study_design.lower() == 'genomics':
            # Genomics data
            df = self._generate_genomics_data(sample_size, parameters)
        elif study_design.lower() in ['case_control', 'case-control']:
            # Case-control study data
            df = self._generate_case_control_data(sample_size, parameters)
        else:
            # Default: simple two-group comparison
            df = self._generate_rct_data(sample_size, parameters)

        # Save data
        data_path = os.path.join(work_dir, 'study_data.csv')
        df.to_csv(data_path, index=False)

        return data_path

    def _generate_rct_data(self, n: int, params: Dict[str, Any]) -> pd.DataFrame:
        """Generate RCT data with treatment and control groups"""
        effect_size = params.get('effect_size', 0.5)
        baseline_mean = params.get('baseline_mean', 100)
        baseline_std = params.get('baseline_std', 15)

        # Randomize to treatment/control
        treatment = np.random.binomial(1, 0.5, n)

        # Generate outcome with treatment effect
        outcome = np.random.normal(
            baseline_mean + treatment * effect_size * baseline_std,
            baseline_std,
            n
        )

        # Add covariates
        age = np.random.normal(50, 15, n)
        sex = np.random.binomial(1, 0.5, n)

        return pd.DataFrame({
            'patient_id': range(1, n+1),
            'treatment': treatment,
            'outcome': outcome,
            'age': age,
            'sex': sex
        })

    def _generate_cohort_data(self, n: int, params: Dict[str, Any]) -> pd.DataFrame:
        """Generate cohort study data"""
        exposure_prevalence = params.get('exposure_prevalence', 0.3)
        risk_ratio = params.get('risk_ratio', 2.0)
        baseline_risk = params.get('baseline_risk', 0.1)

        # Generate exposure
        exposed = np.random.binomial(1, exposure_prevalence, n)

        # Generate disease outcome based on exposure
        disease_prob = baseline_risk * (1 + exposed * (risk_ratio - 1))
        disease = np.random.binomial(1, disease_prob, n)

        # Covariates
        age = np.random.normal(45, 12, n)
        smoking = np.random.binomial(1, 0.25, n)

        return pd.DataFrame({
            'subject_id': range(1, n+1),
            'exposed': exposed,
            'disease': disease,
            'age': age,
            'smoking': smoking
        })

    def _generate_survival_data(self, n: int, params: Dict[str, Any]) -> pd.DataFrame:
        """Generate survival analysis data"""
        hazard_ratio = params.get('hazard_ratio', 0.7)
        baseline_hazard = params.get('baseline_hazard', 0.01)
        max_followup = params.get('max_followup', 1825)  # 5 years in days

        # Treatment assignment
        treatment = np.random.binomial(1, 0.5, n)

        # Generate survival times using exponential distribution
        hazard = baseline_hazard * np.exp(treatment * np.log(hazard_ratio))
        survival_time = np.random.exponential(1/hazard, n)

        # Censoring
        censoring_time = np.random.uniform(0, max_followup, n)
        observed_time = np.minimum(survival_time, censoring_time)
        event = (survival_time <= censoring_time).astype(int)

        # Covariates
        age = np.random.normal(60, 10, n)
        stage = np.random.choice([1, 2, 3, 4], n, p=[0.2, 0.3, 0.3, 0.2])

        return pd.DataFrame({
            'patient_id': range(1, n+1),
            'treatment': treatment,
            'time': observed_time,
            'event': event,
            'age': age,
            'stage': stage
        })

    def _generate_genomics_data(self, n: int, params: Dict[str, Any]) -> pd.DataFrame:
        """Generate genomics data (gene expression or GWAS)"""
        n_genes = params.get('n_genes', 100)
        n_de_genes = params.get('n_differentially_expressed', 20)
        fold_change = params.get('fold_change', 2.0)

        # Group assignment
        group = np.random.binomial(1, 0.5, n)

        data = {'subject_id': range(1, n+1), 'group': group}

        # Generate gene expression data
        for i in range(n_genes):
            if i < n_de_genes:
                # Differentially expressed
                expression = np.random.normal(10 + group * np.log2(fold_change), 1, n)
            else:
                # Not differentially expressed
                expression = np.random.normal(10, 1, n)

            data[f'gene_{i+1}'] = expression

        return pd.DataFrame(data)

    def _generate_case_control_data(self, n: int, params: Dict[str, Any]) -> pd.DataFrame:
        """Generate case-control study data"""
        n_cases = n // 2
        n_controls = n - n_cases

        odds_ratio = params.get('odds_ratio', 2.5)
        exposure_prevalence_controls = params.get('exposure_prev_controls', 0.3)

        # Calculate exposure prevalence in cases
        # OR = (a/c) / (b/d) where a=exposed cases, b=unexposed cases, c=exposed controls, d=unexposed controls
        exposure_prevalence_cases = (odds_ratio * exposure_prevalence_controls) / (
            1 + exposure_prevalence_controls * (odds_ratio - 1)
        )

        # Generate cases
        cases_exposure = np.random.binomial(1, exposure_prevalence_cases, n_cases)
        cases_df = pd.DataFrame({
            'subject_id': range(1, n_cases+1),
            'case_status': 1,
            'exposure': cases_exposure,
            'age': np.random.normal(55, 10, n_cases),
            'sex': np.random.binomial(1, 0.5, n_cases)
        })

        # Generate controls
        controls_exposure = np.random.binomial(1, exposure_prevalence_controls, n_controls)
        controls_df = pd.DataFrame({
            'subject_id': range(n_cases+1, n+1),
            'case_status': 0,
            'exposure': controls_exposure,
            'age': np.random.normal(55, 10, n_controls),
            'sex': np.random.binomial(1, 0.5, n_controls)
        })

        return pd.concat([cases_df, controls_df], ignore_index=True)

    def _perform_analysis(
        self,
        data_path: str,
        primary_analysis: str,
        parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Perform primary statistical analysis"""
        from .statistical_analysis_tool import StatisticalAnalysisTool
        from .survival_analysis_tool import SurvivalAnalysisTool

        df = pd.read_csv(data_path)

        # Map analysis type to tool
        if 'survival' in primary_analysis.lower() or 'cox' in primary_analysis.lower():
            tool = SurvivalAnalysisTool()
            result_json = tool.forward(
                analysis_type='cox_regression',
                data_path=data_path,
                parameters=json.dumps({
                    'time_col': 'time',
                    'event_col': 'event',
                    'covariates': ['treatment', 'age', 'stage']
                })
            )
        elif 'logistic' in primary_analysis.lower():
            tool = StatisticalAnalysisTool()
            result_json = tool.forward(
                analysis_type='logistic_regression',
                data_path=data_path,
                parameters=json.dumps({
                    'dependent_var': parameters.get('outcome_var', 'disease'),
                    'independent_vars': parameters.get('predictors', ['exposure', 'age'])
                })
            )
        elif 'anova' in primary_analysis.lower():
            tool = StatisticalAnalysisTool()
            result_json = tool.forward(
                analysis_type='anova_oneway',
                data_path=data_path,
                parameters=json.dumps({
                    'dependent_var': parameters.get('outcome_var', 'outcome'),
                    'group_var': parameters.get('group_var', 'treatment')
                })
            )
        else:  # Default to t-test
            tool = StatisticalAnalysisTool()
            # Determine columns
            if 'treatment' in df.columns and 'outcome' in df.columns:
                # Create separate columns for treatment groups
                treatment_outcome = df[df['treatment'] == 1]['outcome']
                control_outcome = df[df['treatment'] == 0]['outcome']

                temp_df = pd.DataFrame({
                    'treatment_group': treatment_outcome.values,
                    'control_group': control_outcome.values[:len(treatment_outcome)]
                })
                temp_path = data_path.replace('.csv', '_temp.csv')
                temp_df.to_csv(temp_path, index=False)

                result_json = tool.forward(
                    analysis_type='ttest_ind',
                    data_path=temp_path,
                    parameters=json.dumps({
                        'group1_col': 'treatment_group',
                        'group2_col': 'control_group'
                    })
                )
            else:
                result_json = json.dumps({"error": "Could not determine appropriate columns for t-test"})

        return json.loads(result_json)

    def _perform_secondary_analyses(
        self,
        data_path: str,
        study_design: str,
        parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Perform secondary/exploratory analyses"""
        results = {}

        # Power analysis
        from .statistical_analysis_tool import StatisticalAnalysisTool
        stat_tool = StatisticalAnalysisTool()

        power_result = stat_tool.forward(
            analysis_type='power_analysis',
            parameters=json.dumps({
                'effect_size': parameters.get('effect_size', 0.5),
                'alpha': 0.05,
                'power': 0.8
            })
        )
        results['power_analysis'] = json.loads(power_result)

        return results

    def _create_visualizations(
        self,
        data_path: str,
        work_dir: str,
        study_design: str,
        primary_analysis: str
    ) -> Dict[str, str]:
        """Create relevant visualizations"""
        from .biostat_visualization_tool import BiostatVisualizationTool

        viz_tool = BiostatVisualizationTool()
        plots = {}

        df = pd.read_csv(data_path)

        # Create appropriate plots based on study design
        if study_design.lower() == 'survival':
            # Kaplan-Meier curve
            km_path = os.path.join(work_dir, 'kaplan_meier.png')
            viz_tool.forward(
                plot_type='kaplan_meier',
                output_path=km_path,
                data_path=data_path,
                parameters=json.dumps({
                    'time_col': 'time',
                    'event_col': 'event',
                    'group_col': 'treatment'
                })
            )
            plots['kaplan_meier'] = km_path

        elif study_design.lower() == 'genomics':
            # Volcano plot
            volcano_path = os.path.join(work_dir, 'volcano_plot.png')
            # Would need differential expression results first
            plots['volcano_plot'] = "Skipped (requires DE analysis)"

        else:
            # Box plot
            if 'outcome' in df.columns:
                box_path = os.path.join(work_dir, 'box_plot.png')
                group_col = 'treatment' if 'treatment' in df.columns else None
                viz_tool.forward(
                    plot_type='box_plot',
                    output_path=box_path,
                    data_path=data_path,
                    parameters=json.dumps({
                        'value_col': 'outcome',
                        'group_col': group_col
                    })
                )
                plots['box_plot'] = box_path

        return plots

    def _generate_summary(
        self,
        idea: Dict[str, Any],
        primary_results: Dict[str, Any],
        secondary_results: Dict[str, Any]
    ) -> str:
        """Generate experiment summary"""
        summary = []

        summary.append(f"Experiment: {idea.get('Name', 'Biostat Experiment')}")
        summary.append(f"Title: {idea.get('Title', '')}")
        summary.append(f"Study Design: {idea.get('Study_Design', 'Unknown')}")
        summary.append(f"Sample Size: {idea.get('Sample_Size', 'Unknown')}")
        summary.append("")

        summary.append("PRIMARY ANALYSIS RESULTS:")
        if 'error' in primary_results:
            summary.append(f"  Error: {primary_results['error']}")
        elif 'p_value' in primary_results:
            summary.append(f"  P-value: {primary_results['p_value']:.4f}")
            summary.append(f"  Significant: {'Yes' if primary_results.get('significant_at_0.05', False) else 'No'}")
        elif 'test' in primary_results:
            summary.append(f"  Test: {primary_results['test']}")

        if 'power_analysis' in secondary_results:
            summary.append("")
            summary.append("POWER ANALYSIS:")
            pa = secondary_results['power_analysis']
            if 'required_n_per_group' in pa:
                summary.append(f"  Required N per group: {pa['required_n_per_group']}")
            if 'achieved_power' in pa:
                summary.append(f"  Achieved power: {pa['achieved_power']:.3f}")

        return "\n".join(summary)
