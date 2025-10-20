"""
Biostat Visualization Tool

Creates biostatistics-specific visualizations including:
- Kaplan-Meier survival curves
- Forest plots
- Q-Q plots
- Manhattan plots
- Volcano plots
- Box plots and violin plots
"""

from smolagents import Tool
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns


class BiostatVisualizationTool(Tool):
    """
    Creates biostatistics-specific visualizations and plots.
    """

    name: str = "BiostatVisualizationTool"
    description: str = (
        "Creates biostatistics-specific visualizations including: "
        "Kaplan-Meier survival curves, forest plots for meta-analysis, "
        "Q-Q plots for normality testing, Manhattan plots for GWAS, "
        "volcano plots for differential expression, box plots, violin plots. "
        "Saves plots to specified file path and returns plot information."
    )

    inputs = {
        "plot_type": {
            "type": "string",
            "description": (
                "Type of plot to create. Options: "
                "'kaplan_meier', 'forest_plot', 'qq_plot', 'manhattan_plot', "
                "'volcano_plot', 'box_plot', 'violin_plot'"
            )
        },
        "data_path": {
            "type": "string",
            "description": "Path to CSV file with data to plot",
            "nullable": True
        },
        "data_json": {
            "type": "string",
            "description": "JSON string with data if data_path not provided",
            "nullable": True
        },
        "parameters": {
            "type": "string",
            "description": (
                "JSON string with plot-specific parameters like column names, labels, colors. "
                "For KM: {'time_col': 'time', 'event_col': 'event', 'group_col': 'treatment'}. "
                "For forest: {'effect_col': 'effect', 'lower_ci_col': 'ci_lower', 'upper_ci_col': 'ci_upper', 'label_col': 'study'}. "
                "For volcano: {'log2fc_col': 'log2FC', 'pvalue_col': 'pvalue'}. "
                "For Manhattan: {'chr_col': 'chr', 'pos_col': 'pos', 'pvalue_col': 'pvalue'}"
            ),
            "nullable": True
        },
        "output_path": {
            "type": "string",
            "description": "Path to save plot image (e.g., 'plot.png')"
        }
    }

    output_type = "string"

    def forward(
        self,
        plot_type: str,
        output_path: str,
        data_path: Optional[str] = None,
        data_json: Optional[str] = None,
        parameters: Optional[str] = None
    ) -> str:
        """
        Creates the specified plot.

        Args:
            plot_type: Type of plot
            output_path: Path to save plot
            data_path: Path to CSV data file
            data_json: JSON string with data
            parameters: JSON string with plot parameters

        Returns:
            JSON string with plot creation status
        """
        try:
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

            # Route to appropriate plot function
            if plot_type == 'kaplan_meier':
                self._plot_kaplan_meier(df, output_path, params)
            elif plot_type == 'forest_plot':
                self._plot_forest(df, output_path, params)
            elif plot_type == 'qq_plot':
                self._plot_qq(df, output_path, params)
            elif plot_type == 'manhattan_plot':
                self._plot_manhattan(df, output_path, params)
            elif plot_type == 'volcano_plot':
                self._plot_volcano(df, output_path, params)
            elif plot_type == 'box_plot':
                self._plot_box(df, output_path, params)
            elif plot_type == 'violin_plot':
                self._plot_violin(df, output_path, params)
            else:
                return json.dumps({
                    "error": f"Unknown plot type: {plot_type}"
                })

            return json.dumps({
                "status": "success",
                "plot_type": plot_type,
                "output_path": output_path,
                "message": f"{plot_type} plot created successfully"
            })

        except Exception as e:
            import traceback
            return json.dumps({
                "error": str(e),
                "traceback": traceback.format_exc()
            })

    def _plot_kaplan_meier(self, df: pd.DataFrame, output_path: str, params: Dict[str, Any]):
        """Create Kaplan-Meier survival curves"""
        from lifelines import KaplanMeierFitter

        time_col = params.get('time_col', 'time')
        event_col = params.get('event_col', 'event')
        group_col = params.get('group_col')

        fig, ax = plt.subplots(figsize=(10, 6))

        if group_col:
            # Stratified curves
            groups = df[group_col].unique()
            kmf = KaplanMeierFitter()

            for group in groups:
                group_data = df[df[group_col] == group]
                kmf.fit(
                    durations=group_data[time_col],
                    event_observed=group_data[event_col],
                    label=str(group)
                )
                kmf.plot_survival_function(ax=ax)
        else:
            # Single curve
            kmf = KaplanMeierFitter()
            kmf.fit(durations=df[time_col], event_observed=df[event_col])
            kmf.plot_survival_function(ax=ax)

        ax.set_xlabel('Time')
        ax.set_ylabel('Survival Probability')
        ax.set_title('Kaplan-Meier Survival Curve')
        ax.legend()
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_forest(self, df: pd.DataFrame, output_path: str, params: Dict[str, Any]):
        """Create forest plot for meta-analysis"""
        effect_col = params.get('effect_col', 'effect')
        lower_ci_col = params.get('lower_ci_col', 'ci_lower')
        upper_ci_col = params.get('upper_ci_col', 'ci_upper')
        label_col = params.get('label_col', 'study')

        fig, ax = plt.subplots(figsize=(10, len(df) * 0.5 + 2))

        y_pos = np.arange(len(df))

        # Plot point estimates
        ax.scatter(df[effect_col], y_pos, s=100, marker='s', color='black', zorder=3)

        # Plot confidence intervals
        for i, (idx, row) in enumerate(df.iterrows()):
            ax.plot(
                [row[lower_ci_col], row[upper_ci_col]],
                [i, i],
                'k-',
                linewidth=2,
                zorder=2
            )

        # Add vertical line at null effect
        ax.axvline(x=1, color='red', linestyle='--', linewidth=1, alpha=0.5)

        # Labels
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df[label_col])
        ax.set_xlabel('Effect Size (95% CI)')
        ax.set_title('Forest Plot')
        ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_qq(self, df: pd.DataFrame, output_path: str, params: Dict[str, Any]):
        """Create Q-Q plot for normality testing"""
        from scipy import stats

        value_col = params.get('value_col', df.columns[0])

        data = df[value_col].dropna()

        fig, ax = plt.subplots(figsize=(8, 8))

        # Calculate theoretical quantiles
        stats.probplot(data, dist="norm", plot=ax)

        ax.set_title('Q-Q Plot')
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_manhattan(self, df: pd.DataFrame, output_path: str, params: Dict[str, Any]):
        """Create Manhattan plot for GWAS"""
        chr_col = params.get('chr_col', 'chr')
        pos_col = params.get('pos_col', 'pos')
        pvalue_col = params.get('pvalue_col', 'pvalue')

        # Calculate -log10(p-value)
        df = df.copy()
        df['neg_log10_p'] = -np.log10(df[pvalue_col].replace(0, 1e-300))

        # Create figure
        fig, ax = plt.subplots(figsize=(14, 6))

        # Get unique chromosomes
        chromosomes = sorted(df[chr_col].unique())

        # Assign colors alternating by chromosome
        colors = ['#1f77b4', '#ff7f0e']
        x_pos = 0
        x_ticks = []
        x_labels = []

        for i, chrom in enumerate(chromosomes):
            chrom_data = df[df[chr_col] == chrom]

            # Plot points
            ax.scatter(
                chrom_data[pos_col] + x_pos,
                chrom_data['neg_log10_p'],
                c=colors[i % 2],
                s=10,
                alpha=0.7
            )

            # Track position for x-axis
            x_ticks.append(x_pos + chrom_data[pos_col].mean())
            x_labels.append(str(chrom))

            # Update position offset
            x_pos += chrom_data[pos_col].max() + 1e6

        # Add significance threshold lines
        ax.axhline(y=-np.log10(5e-8), color='red', linestyle='--', linewidth=1, label='Genome-wide sig (5e-8)')
        ax.axhline(y=-np.log10(1e-5), color='blue', linestyle='--', linewidth=1, label='Suggestive (1e-5)')

        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel('Chromosome')
        ax.set_ylabel('-log₁₀(p-value)')
        ax.set_title('Manhattan Plot')
        ax.legend()

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_volcano(self, df: pd.DataFrame, output_path: str, params: Dict[str, Any]):
        """Create volcano plot for differential expression"""
        log2fc_col = params.get('log2fc_col', 'log2FoldChange')
        pvalue_col = params.get('pvalue_col', 'pvalue')
        fc_threshold = params.get('fc_threshold', 1.0)
        pvalue_threshold = params.get('pvalue_threshold', 0.05)

        # Calculate -log10(p-value)
        df = df.copy()
        df['neg_log10_p'] = -np.log10(df[pvalue_col].replace(0, 1e-300))

        # Classify points
        df['color'] = 'gray'
        df.loc[(df[log2fc_col] > fc_threshold) & (df[pvalue_col] < pvalue_threshold), 'color'] = 'red'
        df.loc[(df[log2fc_col] < -fc_threshold) & (df[pvalue_col] < pvalue_threshold), 'color'] = 'blue'

        # Create plot
        fig, ax = plt.subplots(figsize=(10, 8))

        # Plot points by color
        for color, label in [('gray', 'NS'), ('red', 'Up'), ('blue', 'Down')]:
            subset = df[df['color'] == color]
            ax.scatter(
                subset[log2fc_col],
                subset['neg_log10_p'],
                c=color,
                s=10,
                alpha=0.6,
                label=label
            )

        # Add threshold lines
        ax.axhline(y=-np.log10(pvalue_threshold), color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax.axvline(x=fc_threshold, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax.axvline(x=-fc_threshold, color='black', linestyle='--', linewidth=1, alpha=0.5)

        ax.set_xlabel('log₂ Fold Change')
        ax.set_ylabel('-log₁₀(p-value)')
        ax.set_title('Volcano Plot')
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_box(self, df: pd.DataFrame, output_path: str, params: Dict[str, Any]):
        """Create box plot"""
        value_col = params.get('value_col')
        group_col = params.get('group_col')

        fig, ax = plt.subplots(figsize=(10, 6))

        if group_col:
            df.boxplot(column=value_col, by=group_col, ax=ax)
            ax.set_title(f'{value_col} by {group_col}')
            ax.set_xlabel(group_col)
        else:
            df.boxplot(column=value_col, ax=ax)
            ax.set_title(f'{value_col}')

        ax.set_ylabel(value_col)
        plt.suptitle('')  # Remove default title

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_violin(self, df: pd.DataFrame, output_path: str, params: Dict[str, Any]):
        """Create violin plot"""
        value_col = params.get('value_col')
        group_col = params.get('group_col')

        fig, ax = plt.subplots(figsize=(10, 6))

        if group_col:
            sns.violinplot(data=df, x=group_col, y=value_col, ax=ax)
        else:
            sns.violinplot(data=df, y=value_col, ax=ax)

        ax.set_title(f'{value_col} Distribution')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
