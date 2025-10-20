"""
Survival Analysis Tool for Biostatistics Research

Performs survival analysis including:
- Kaplan-Meier survival curves
- Cox proportional hazards regression
- Log-rank tests
- Hazard ratios and confidence intervals
"""

from smolagents import Tool
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


class SurvivalAnalysisTool(Tool):
    """
    Performs survival analysis for time-to-event data.
    Supports Kaplan-Meier estimation, Cox regression, and log-rank tests.
    """

    name: str = "SurvivalAnalysisTool"
    description: str = (
        "Performs survival analysis for time-to-event data including: "
        "Kaplan-Meier survival curves, Cox proportional hazards regression, "
        "log-rank tests, hazard ratios with confidence intervals. "
        "Returns detailed survival statistics and can generate survival plots."
    )

    inputs = {
        "analysis_type": {
            "type": "string",
            "description": (
                "Type of survival analysis. Options: "
                "'kaplan_meier' (survival curve estimation), "
                "'cox_regression' (proportional hazards regression), "
                "'log_rank' (compare survival curves between groups)"
            )
        },
        "data_path": {
            "type": "string",
            "description": "Path to CSV file with survival data (must include time and event columns)",
            "nullable": True
        },
        "data_json": {
            "type": "string",
            "description": "JSON string with data as {'column_name': [values]} if data_path not provided",
            "nullable": True
        },
        "parameters": {
            "type": "string",
            "description": (
                "JSON string with analysis parameters. "
                "For all: {'time_col': 'time', 'event_col': 'event'}. "
                "For Kaplan-Meier: add {'group_col': 'treatment'} for stratified curves. "
                "For Cox: add {'covariates': ['age', 'treatment', 'stage']}. "
                "For log-rank: add {'group_col': 'treatment'}"
            ),
            "nullable": True
        },
        "output_path": {
            "type": "string",
            "description": "Path to save results JSON file",
            "nullable": True
        }
    }

    output_type = "string"

    def forward(
        self,
        analysis_type: str,
        data_path: Optional[str] = None,
        data_json: Optional[str] = None,
        parameters: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> str:
        """
        Executes the specified survival analysis.

        Args:
            analysis_type: Type of survival analysis
            data_path: Path to CSV data file
            data_json: JSON string with data
            parameters: JSON string with analysis parameters
            output_path: Path to save results

        Returns:
            JSON string with analysis results
        """
        try:
            # Import lifelines for survival analysis
            from lifelines import KaplanMeierFitter, CoxPHFitter
            from lifelines.statistics import logrank_test, multivariate_logrank_test

            # Load data
            if data_path:
                df = pd.read_csv(data_path)
            elif data_json:
                data_dict = json.loads(data_json)
                df = pd.DataFrame(data_dict)
            else:
                return json.dumps({
                    "error": "Either data_path or data_json must be provided"
                })

            # Parse parameters
            params = json.loads(parameters) if parameters else {}
            time_col = params.get('time_col', 'time')
            event_col = params.get('event_col', 'event')

            # Route to appropriate analysis
            if analysis_type == 'kaplan_meier':
                result = self._kaplan_meier(df, time_col, event_col, params)
            elif analysis_type == 'cox_regression':
                result = self._cox_regression(df, time_col, event_col, params)
            elif analysis_type == 'log_rank':
                result = self._log_rank_test(df, time_col, event_col, params)
            else:
                return json.dumps({
                    "error": f"Unknown analysis type: {analysis_type}"
                })

            # Save results if output path provided
            if output_path:
                with open(output_path, 'w') as f:
                    json.dump(result, f, indent=2)

            return json.dumps(result, indent=2)

        except Exception as e:
            import traceback
            return json.dumps({
                "error": str(e),
                "traceback": traceback.format_exc()
            })

    def _kaplan_meier(
        self,
        df: pd.DataFrame,
        time_col: str,
        event_col: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Kaplan-Meier survival curve estimation"""
        from lifelines import KaplanMeierFitter

        group_col = params.get('group_col')

        result = {
            "test": "Kaplan-Meier Survival Analysis",
            "time_column": time_col,
            "event_column": event_col
        }

        if group_col:
            # Stratified analysis by groups
            groups = df[group_col].unique()
            result["stratified"] = True
            result["groups"] = {}

            for group in groups:
                group_data = df[df[group_col] == group]
                kmf = KaplanMeierFitter()
                kmf.fit(
                    durations=group_data[time_col],
                    event_observed=group_data[event_col],
                    label=str(group)
                )

                result["groups"][str(group)] = {
                    "n": int(len(group_data)),
                    "n_events": int(group_data[event_col].sum()),
                    "median_survival_time": float(kmf.median_survival_time_) if kmf.median_survival_time_ is not None else None,
                    "survival_at_times": {
                        "1_year": float(kmf.survival_function_at_times(365).iloc[0]) if 365 in kmf.survival_function_.index or max(kmf.survival_function_.index) >= 365 else None,
                        "3_year": float(kmf.survival_function_at_times(1095).iloc[0]) if 1095 in kmf.survival_function_.index or max(kmf.survival_function_.index) >= 1095 else None,
                        "5_year": float(kmf.survival_function_at_times(1825).iloc[0]) if 1825 in kmf.survival_function_.index or max(kmf.survival_function_.index) >= 1825 else None
                    },
                    "confidence_intervals": {
                        "median_survival_ci": [
                            float(kmf.confidence_interval_.iloc[:, 0].min()),
                            float(kmf.confidence_interval_.iloc[:, 1].max())
                        ] if hasattr(kmf, 'confidence_interval_') else None
                    }
                }
        else:
            # Overall survival curve
            kmf = KaplanMeierFitter()
            kmf.fit(durations=df[time_col], event_observed=df[event_col])

            result["stratified"] = False
            result["overall"] = {
                "n": int(len(df)),
                "n_events": int(df[event_col].sum()),
                "median_survival_time": float(kmf.median_survival_time_) if kmf.median_survival_time_ is not None else None,
                "survival_at_times": {
                    "1_year": float(kmf.survival_function_at_times(365).iloc[0]) if 365 in kmf.survival_function_.index or max(kmf.survival_function_.index) >= 365 else None,
                    "3_year": float(kmf.survival_function_at_times(1095).iloc[0]) if 1095 in kmf.survival_function_.index or max(kmf.survival_function_.index) >= 1095 else None,
                    "5_year": float(kmf.survival_function_at_times(1825).iloc[0]) if 1825 in kmf.survival_function_.index or max(kmf.survival_function_.index) >= 1825 else None
                }
            }

        return result

    def _cox_regression(
        self,
        df: pd.DataFrame,
        time_col: str,
        event_col: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Cox proportional hazards regression"""
        from lifelines import CoxPHFitter

        covariates = params.get('covariates', [])

        if not covariates:
            return {"error": "Cox regression requires covariates to be specified"}

        # Prepare data
        analysis_df = df[[time_col, event_col] + covariates].dropna()

        # Fit Cox model
        cph = CoxPHFitter()
        cph.fit(analysis_df, duration_col=time_col, event_col=event_col)

        # Extract results
        result = {
            "test": "Cox Proportional Hazards Regression",
            "time_column": time_col,
            "event_column": event_col,
            "n_observations": int(len(analysis_df)),
            "n_events": int(analysis_df[event_col].sum()),
            "concordance_index": float(cph.concordance_index_),
            "log_likelihood": float(cph.log_likelihood_),
            "aic": float(cph.AIC_),
            "partial_aic": float(cph.AIC_partial_),
            "covariates": {}
        }

        # Extract covariate statistics
        summary = cph.summary

        for covariate in covariates:
            if covariate in summary.index:
                result["covariates"][covariate] = {
                    "coefficient": float(summary.loc[covariate, 'coef']),
                    "hazard_ratio": float(summary.loc[covariate, 'exp(coef)']),
                    "se_coef": float(summary.loc[covariate, 'se(coef)']),
                    "z_score": float(summary.loc[covariate, 'z']),
                    "p_value": float(summary.loc[covariate, 'p']),
                    "ci_95_lower": float(summary.loc[covariate, 'exp(coef) lower 95%']),
                    "ci_95_upper": float(summary.loc[covariate, 'exp(coef) upper 95%']),
                    "significant_at_0.05": summary.loc[covariate, 'p'] < 0.05
                }

        # Proportional hazards assumption test
        try:
            from lifelines.statistics import proportional_hazard_test
            ph_test = proportional_hazard_test(cph, analysis_df, time_transform='rank')
            result["proportional_hazards_test"] = {
                "p_value": float(ph_test.summary['p'].min()),
                "assumption_satisfied": ph_test.summary['p'].min() > 0.05
            }
        except Exception:
            result["proportional_hazards_test"] = "Could not perform test"

        return result

    def _log_rank_test(
        self,
        df: pd.DataFrame,
        time_col: str,
        event_col: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Log-rank test for comparing survival curves"""
        from lifelines.statistics import logrank_test

        group_col = params.get('group_col')

        if not group_col:
            return {"error": "Log-rank test requires group_col to be specified"}

        groups = df[group_col].unique()

        if len(groups) != 2:
            return {"error": f"Log-rank test requires exactly 2 groups, found {len(groups)}"}

        # Split data by groups
        group1_data = df[df[group_col] == groups[0]]
        group2_data = df[df[group_col] == groups[1]]

        # Perform log-rank test
        results = logrank_test(
            durations_A=group1_data[time_col],
            durations_B=group2_data[time_col],
            event_observed_A=group1_data[event_col],
            event_observed_B=group2_data[event_col]
        )

        return {
            "test": "Log-Rank Test",
            "group1": str(groups[0]),
            "group2": str(groups[1]),
            "group1_n": int(len(group1_data)),
            "group1_events": int(group1_data[event_col].sum()),
            "group2_n": int(len(group2_data)),
            "group2_events": int(group2_data[event_col].sum()),
            "test_statistic": float(results.test_statistic),
            "p_value": float(results.p_value),
            "degrees_of_freedom": 1,
            "significant_at_0.05": results.p_value < 0.05,
            "interpretation": "Survival curves are significantly different" if results.p_value < 0.05 else "No significant difference in survival curves"
        }
