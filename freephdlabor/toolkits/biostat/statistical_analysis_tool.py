"""
Statistical Analysis Tool for Biostatistics Research

Performs common statistical tests and analyses including:
- T-tests (independent, paired, one-sample)
- ANOVA (one-way, two-way, repeated measures)
- Chi-square tests
- Linear and logistic regression
- Mixed effects models
- Power analysis
"""

from smolagents import Tool
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


class StatisticalAnalysisTool(Tool):
    """
    Performs comprehensive statistical analyses for biostatistics research.
    Supports hypothesis testing, regression models, mixed effects models, and power analysis.
    """

    name: str = "StatisticalAnalysisTool"
    description: str = (
        "Performs statistical analyses for biostatistics research including: "
        "t-tests (independent, paired, one-sample), ANOVA (one-way, two-way), "
        "chi-square tests, correlation analysis, linear regression, logistic regression, "
        "mixed effects models, and power analysis. "
        "Returns detailed statistical results including test statistics, p-values, "
        "confidence intervals, and effect sizes."
    )

    inputs = {
        "analysis_type": {
            "type": "string",
            "description": (
                "Type of statistical analysis to perform. Options: "
                "'ttest_ind' (independent t-test), 'ttest_paired' (paired t-test), "
                "'ttest_1samp' (one-sample t-test), 'anova_oneway' (one-way ANOVA), "
                "'anova_twoway' (two-way ANOVA), 'chi_square' (chi-square test), "
                "'correlation' (Pearson/Spearman correlation), 'linear_regression', "
                "'logistic_regression', 'mixed_effects', 'power_analysis'"
            )
        },
        "data_path": {
            "type": "string",
            "description": "Path to CSV file containing the data to analyze",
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
                "JSON string with analysis-specific parameters. "
                "For t-tests: {'group1_col': 'col_name', 'group2_col': 'col_name', 'alternative': 'two-sided'}. "
                "For ANOVA: {'dependent_var': 'outcome', 'independent_vars': ['factor1', 'factor2']}. "
                "For regression: {'dependent_var': 'y', 'independent_vars': ['x1', 'x2']}. "
                "For power analysis: {'effect_size': 0.5, 'alpha': 0.05, 'power': 0.8, 'n': null}"
            ),
            "nullable": True
        },
        "output_path": {
            "type": "string",
            "description": "Path to save results CSV/JSON file",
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
        Executes the specified statistical analysis.

        Args:
            analysis_type: Type of statistical analysis
            data_path: Path to CSV data file
            data_json: JSON string with data
            parameters: JSON string with analysis parameters
            output_path: Path to save results

        Returns:
            JSON string with analysis results
        """
        try:
            # Import required libraries
            from scipy import stats
            import statsmodels.api as sm
            from statsmodels.formula.api import ols, mixedlm, logit
            from statsmodels.stats.power import TTestIndPower, TTestPower
            from statsmodels.stats.anova import anova_lm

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

            # Route to appropriate analysis
            if analysis_type == 'ttest_ind':
                result = self._ttest_independent(df, params)
            elif analysis_type == 'ttest_paired':
                result = self._ttest_paired(df, params)
            elif analysis_type == 'ttest_1samp':
                result = self._ttest_1sample(df, params)
            elif analysis_type == 'anova_oneway':
                result = self._anova_oneway(df, params)
            elif analysis_type == 'anova_twoway':
                result = self._anova_twoway(df, params)
            elif analysis_type == 'chi_square':
                result = self._chi_square(df, params)
            elif analysis_type == 'correlation':
                result = self._correlation(df, params)
            elif analysis_type == 'linear_regression':
                result = self._linear_regression(df, params)
            elif analysis_type == 'logistic_regression':
                result = self._logistic_regression(df, params)
            elif analysis_type == 'mixed_effects':
                result = self._mixed_effects(df, params)
            elif analysis_type == 'power_analysis':
                result = self._power_analysis(params)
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

    def _ttest_independent(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Independent samples t-test"""
        from scipy import stats

        group1_col = params.get('group1_col')
        group2_col = params.get('group2_col')
        alternative = params.get('alternative', 'two-sided')
        equal_var = params.get('equal_var', True)

        group1 = df[group1_col].dropna()
        group2 = df[group2_col].dropna()

        # Perform t-test
        t_stat, p_value = stats.ttest_ind(group1, group2, equal_var=equal_var, alternative=alternative)

        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt(((len(group1)-1)*group1.std()**2 + (len(group2)-1)*group2.std()**2) / (len(group1)+len(group2)-2))
        cohens_d = (group1.mean() - group2.mean()) / pooled_std

        # Confidence interval
        se = pooled_std * np.sqrt(1/len(group1) + 1/len(group2))
        ci_95 = (group1.mean() - group2.mean() - 1.96*se, group1.mean() - group2.mean() + 1.96*se)

        return {
            "test": "Independent Samples T-Test",
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "degrees_of_freedom": len(group1) + len(group2) - 2,
            "cohens_d": float(cohens_d),
            "mean_difference": float(group1.mean() - group2.mean()),
            "ci_95": [float(ci_95[0]), float(ci_95[1])],
            "group1_mean": float(group1.mean()),
            "group1_std": float(group1.std()),
            "group1_n": int(len(group1)),
            "group2_mean": float(group2.mean()),
            "group2_std": float(group2.std()),
            "group2_n": int(len(group2)),
            "significant_at_0.05": p_value < 0.05
        }

    def _ttest_paired(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Paired samples t-test"""
        from scipy import stats

        group1_col = params.get('group1_col')
        group2_col = params.get('group2_col')
        alternative = params.get('alternative', 'two-sided')

        group1 = df[group1_col].dropna()
        group2 = df[group2_col].dropna()

        t_stat, p_value = stats.ttest_rel(group1, group2, alternative=alternative)

        # Effect size
        diff = group1 - group2
        cohens_d = diff.mean() / diff.std()

        return {
            "test": "Paired Samples T-Test",
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "degrees_of_freedom": len(group1) - 1,
            "cohens_d": float(cohens_d),
            "mean_difference": float(diff.mean()),
            "std_difference": float(diff.std()),
            "n_pairs": int(len(group1)),
            "significant_at_0.05": p_value < 0.05
        }

    def _ttest_1sample(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """One-sample t-test"""
        from scipy import stats

        column = params.get('column')
        pop_mean = params.get('population_mean', 0)
        alternative = params.get('alternative', 'two-sided')

        data = df[column].dropna()
        t_stat, p_value = stats.ttest_1samp(data, pop_mean, alternative=alternative)

        return {
            "test": "One-Sample T-Test",
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "degrees_of_freedom": len(data) - 1,
            "sample_mean": float(data.mean()),
            "sample_std": float(data.std()),
            "population_mean": float(pop_mean),
            "n": int(len(data)),
            "significant_at_0.05": p_value < 0.05
        }

    def _anova_oneway(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """One-way ANOVA"""
        from scipy import stats
        import statsmodels.api as sm
        from statsmodels.formula.api import ols
        from statsmodels.stats.anova import anova_lm

        dependent_var = params.get('dependent_var')
        group_var = params.get('group_var')

        # Group data
        groups = [group[dependent_var].dropna() for name, group in df.groupby(group_var)]

        # Perform ANOVA
        f_stat, p_value = stats.f_oneway(*groups)

        # Calculate eta squared (effect size)
        grand_mean = df[dependent_var].mean()
        ss_between = sum(len(g) * (g.mean() - grand_mean)**2 for g in groups)
        ss_total = sum((df[dependent_var] - grand_mean)**2)
        eta_squared = ss_between / ss_total

        return {
            "test": "One-Way ANOVA",
            "f_statistic": float(f_stat),
            "p_value": float(p_value),
            "eta_squared": float(eta_squared),
            "n_groups": len(groups),
            "group_means": {f"group_{i}": float(g.mean()) for i, g in enumerate(groups)},
            "group_sizes": {f"group_{i}": int(len(g)) for i, g in enumerate(groups)},
            "significant_at_0.05": p_value < 0.05
        }

    def _anova_twoway(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Two-way ANOVA"""
        from statsmodels.formula.api import ols
        from statsmodels.stats.anova import anova_lm

        dependent_var = params.get('dependent_var')
        factor1 = params.get('factor1')
        factor2 = params.get('factor2')

        # Build formula
        formula = f"{dependent_var} ~ C({factor1}) + C({factor2}) + C({factor1}):C({factor2})"
        model = ols(formula, data=df).fit()
        anova_table = anova_lm(model, typ=2)

        results = {
            "test": "Two-Way ANOVA",
            "anova_table": anova_table.to_dict()
        }

        for factor in anova_table.index:
            results[factor] = {
                "F": float(anova_table.loc[factor, 'F']),
                "p_value": float(anova_table.loc[factor, 'PR(>F)']),
                "significant_at_0.05": anova_table.loc[factor, 'PR(>F)'] < 0.05
            }

        return results

    def _chi_square(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Chi-square test of independence"""
        from scipy import stats

        var1 = params.get('var1')
        var2 = params.get('var2')

        # Create contingency table
        contingency_table = pd.crosstab(df[var1], df[var2])

        # Perform chi-square test
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)

        # Cramér's V (effect size)
        n = contingency_table.sum().sum()
        min_dim = min(contingency_table.shape[0], contingency_table.shape[1]) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim))

        return {
            "test": "Chi-Square Test of Independence",
            "chi2_statistic": float(chi2),
            "p_value": float(p_value),
            "degrees_of_freedom": int(dof),
            "cramers_v": float(cramers_v),
            "contingency_table": contingency_table.to_dict(),
            "significant_at_0.05": p_value < 0.05
        }

    def _correlation(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Correlation analysis"""
        from scipy import stats

        var1 = params.get('var1')
        var2 = params.get('var2')
        method = params.get('method', 'pearson')

        x = df[var1].dropna()
        y = df[var2].dropna()

        if method == 'pearson':
            r, p_value = stats.pearsonr(x, y)
        elif method == 'spearman':
            r, p_value = stats.spearmanr(x, y)
        else:
            return {"error": f"Unknown correlation method: {method}"}

        return {
            "test": f"{method.capitalize()} Correlation",
            "correlation_coefficient": float(r),
            "p_value": float(p_value),
            "n": int(len(x)),
            "significant_at_0.05": p_value < 0.05
        }

    def _linear_regression(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Linear regression"""
        import statsmodels.api as sm

        dependent_var = params.get('dependent_var')
        independent_vars = params.get('independent_vars')

        y = df[dependent_var]
        X = df[independent_vars]
        X = sm.add_constant(X)

        model = sm.OLS(y, X).fit()

        return {
            "test": "Linear Regression",
            "r_squared": float(model.rsquared),
            "adjusted_r_squared": float(model.rsquared_adj),
            "f_statistic": float(model.fvalue),
            "f_pvalue": float(model.f_pvalue),
            "aic": float(model.aic),
            "bic": float(model.bic),
            "coefficients": {k: float(v) for k, v in model.params.items()},
            "p_values": {k: float(v) for k, v in model.pvalues.items()},
            "confidence_intervals": {k: [float(v[0]), float(v[1])] for k, v in model.conf_int().iterrows()},
            "n_observations": int(model.nobs)
        }

    def _logistic_regression(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Logistic regression"""
        import statsmodels.api as sm
        from statsmodels.formula.api import logit

        dependent_var = params.get('dependent_var')
        independent_vars = params.get('independent_vars')

        y = df[dependent_var]
        X = df[independent_vars]
        X = sm.add_constant(X)

        model = sm.Logit(y, X).fit()

        return {
            "test": "Logistic Regression",
            "pseudo_r_squared": float(model.prsquared),
            "log_likelihood": float(model.llf),
            "aic": float(model.aic),
            "bic": float(model.bic),
            "coefficients": {k: float(v) for k, v in model.params.items()},
            "odds_ratios": {k: float(np.exp(v)) for k, v in model.params.items()},
            "p_values": {k: float(v) for k, v in model.pvalues.items()},
            "confidence_intervals": {k: [float(v[0]), float(v[1])] for k, v in model.conf_int().iterrows()},
            "n_observations": int(model.nobs)
        }

    def _mixed_effects(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Mixed effects model"""
        from statsmodels.formula.api import mixedlm

        dependent_var = params.get('dependent_var')
        fixed_effects = params.get('fixed_effects')
        random_effect = params.get('random_effect')

        formula = f"{dependent_var} ~ {' + '.join(fixed_effects)}"
        model = mixedlm(formula, df, groups=df[random_effect]).fit()

        return {
            "test": "Mixed Effects Model",
            "log_likelihood": float(model.llf),
            "aic": float(model.aic),
            "bic": float(model.bic),
            "fixed_effects": {k: float(v) for k, v in model.fe_params.items()},
            "p_values": {k: float(v) for k, v in model.pvalues.items()},
            "random_effects_variance": float(model.cov_re.iloc[0, 0]) if hasattr(model, 'cov_re') else None,
            "n_observations": int(model.nobs)
        }

    def _power_analysis(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Statistical power analysis"""
        from statsmodels.stats.power import TTestIndPower

        effect_size = params.get('effect_size')
        alpha = params.get('alpha', 0.05)
        power = params.get('power', 0.8)
        n = params.get('n')
        ratio = params.get('ratio', 1.0)

        analysis = TTestIndPower()

        if n is None:
            # Calculate required sample size
            n_calculated = analysis.solve_power(
                effect_size=effect_size,
                alpha=alpha,
                power=power,
                ratio=ratio,
                alternative='two-sided'
            )

            return {
                "test": "Power Analysis (Sample Size Calculation)",
                "effect_size": float(effect_size),
                "alpha": float(alpha),
                "desired_power": float(power),
                "required_n_per_group": int(np.ceil(n_calculated)),
                "total_required_n": int(np.ceil(n_calculated * (1 + ratio)))
            }
        else:
            # Calculate achieved power
            power_calculated = analysis.solve_power(
                effect_size=effect_size,
                nobs1=n,
                alpha=alpha,
                ratio=ratio,
                alternative='two-sided'
            )

            return {
                "test": "Power Analysis (Power Calculation)",
                "effect_size": float(effect_size),
                "alpha": float(alpha),
                "n_per_group": int(n),
                "achieved_power": float(power_calculated)
            }
