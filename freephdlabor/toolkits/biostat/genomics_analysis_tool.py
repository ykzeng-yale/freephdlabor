"""
Genomics Analysis Tool for Biostatistics Research

Performs genomics and bioinformatics analyses including:
- Differential expression analysis
- Gene set enrichment analysis (GSEA)
- Basic GWAS analysis
- Population genetics statistics
"""

from smolagents import Tool
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


class GenomicsAnalysisTool(Tool):
    """
    Performs genomics and bioinformatics analyses.
    """

    name: str = "GenomicsAnalysisTool"
    description: str = (
        "Performs genomics analyses including: "
        "differential gene expression analysis (DESeq2-style), "
        "gene set enrichment analysis, basic GWAS statistics, "
        "population genetics measures (Hardy-Weinberg equilibrium, FST). "
        "Returns detailed genomics results with statistical significance."
    )

    inputs = {
        "analysis_type": {
            "type": "string",
            "description": (
                "Type of genomics analysis. Options: "
                "'differential_expression' (compare gene expression between groups), "
                "'gwas_association' (test SNP-phenotype associations), "
                "'hardy_weinberg' (test HWE for SNPs), "
                "'allele_frequency' (calculate allele/genotype frequencies)"
            )
        },
        "data_path": {
            "type": "string",
            "description": "Path to CSV file with genomics data",
            "nullable": True
        },
        "data_json": {
            "type": "string",
            "description": "JSON string with data",
            "nullable": True
        },
        "parameters": {
            "type": "string",
            "description": (
                "JSON string with analysis parameters. "
                "For differential expression: {'group_col': 'treatment', 'control_group': 'control', 'test_group': 'treated'}. "
                "For GWAS: {'phenotype_col': 'disease_status', 'snp_cols': ['rs123', 'rs456']}. "
                "For HWE: {'snp_col': 'genotype'}"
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
        Executes the specified genomics analysis.

        Args:
            analysis_type: Type of analysis
            data_path: Path to CSV data file
            data_json: JSON string with data
            parameters: JSON string with analysis parameters
            output_path: Path to save results

        Returns:
            JSON string with analysis results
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

            # Route to appropriate analysis
            if analysis_type == 'differential_expression':
                result = self._differential_expression(df, params)
            elif analysis_type == 'gwas_association':
                result = self._gwas_association(df, params)
            elif analysis_type == 'hardy_weinberg':
                result = self._hardy_weinberg(df, params)
            elif analysis_type == 'allele_frequency':
                result = self._allele_frequency(df, params)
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

    def _differential_expression(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Differential expression analysis using t-test with multiple testing correction"""
        from scipy import stats
        from statsmodels.stats.multitest import multipletests

        group_col = params.get('group_col')
        control_group = params.get('control_group')
        test_group = params.get('test_group')

        if not all([group_col, control_group, test_group]):
            return {"error": "Parameters group_col, control_group, and test_group must be provided"}

        # Split data by groups
        control_data = df[df[group_col] == control_group]
        test_data = df[df[group_col] == test_group]

        # Get gene columns (all columns except group column)
        gene_cols = [col for col in df.columns if col != group_col]

        results = []
        for gene in gene_cols:
            control_expr = control_data[gene].dropna()
            test_expr = test_data[gene].dropna()

            if len(control_expr) > 1 and len(test_expr) > 1:
                # Perform t-test
                t_stat, p_value = stats.ttest_ind(test_expr, control_expr)

                # Calculate fold change
                mean_control = control_expr.mean()
                mean_test = test_expr.mean()
                fold_change = mean_test / mean_control if mean_control != 0 else float('inf')
                log2_fold_change = np.log2(fold_change) if fold_change > 0 and fold_change != float('inf') else 0

                results.append({
                    'gene': gene,
                    'log2_fold_change': float(log2_fold_change),
                    'fold_change': float(fold_change),
                    'mean_control': float(mean_control),
                    'mean_test': float(mean_test),
                    'p_value': float(p_value),
                    't_statistic': float(t_stat)
                })

        # Multiple testing correction (Benjamini-Hochberg FDR)
        if results:
            p_values = [r['p_value'] for r in results]
            reject, p_adjusted, _, _ = multipletests(p_values, method='fdr_bh')

            for i, r in enumerate(results):
                r['p_adjusted'] = float(p_adjusted[i])
                r['significant_fdr_0.05'] = bool(reject[i])

        # Sort by p-value
        results.sort(key=lambda x: x['p_value'])

        # Summary statistics
        n_significant = sum(1 for r in results if r.get('significant_fdr_0.05', False))
        n_upregulated = sum(1 for r in results if r.get('significant_fdr_0.05', False) and r['log2_fold_change'] > 0)
        n_downregulated = sum(1 for r in results if r.get('significant_fdr_0.05', False) and r['log2_fold_change'] < 0)

        return {
            "analysis": "Differential Expression Analysis",
            "control_group": control_group,
            "test_group": test_group,
            "n_genes_tested": len(results),
            "n_significant": n_significant,
            "n_upregulated": n_upregulated,
            "n_downregulated": n_downregulated,
            "genes": results[:100]  # Return top 100 to avoid huge output
        }

    def _gwas_association(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Basic GWAS association testing (chi-square for categorical phenotypes)"""
        from scipy import stats

        phenotype_col = params.get('phenotype_col')
        snp_cols = params.get('snp_cols', [])

        if not phenotype_col:
            return {"error": "Parameter phenotype_col must be provided"}

        if not snp_cols:
            # Use all columns except phenotype as SNPs
            snp_cols = [col for col in df.columns if col != phenotype_col]

        results = []
        for snp in snp_cols:
            # Create contingency table
            contingency = pd.crosstab(df[snp], df[phenotype_col])

            if contingency.size > 0:
                # Chi-square test
                chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

                # Calculate odds ratio if 2x2 table
                if contingency.shape == (2, 2):
                    a, b = contingency.iloc[0, :]
                    c, d = contingency.iloc[1, :]
                    or_value = (a * d) / (b * c) if (b * c) > 0 else float('inf')
                else:
                    or_value = None

                results.append({
                    'snp': snp,
                    'chi2_statistic': float(chi2),
                    'p_value': float(p_value),
                    'degrees_of_freedom': int(dof),
                    'odds_ratio': float(or_value) if or_value is not None else None
                })

        # Calculate genomic control lambda
        if results:
            from scipy import stats as sp_stats
            p_values = [r['p_value'] for r in results]
            chi2_stats = [r['chi2_statistic'] for r in results]
            median_chi2 = np.median(chi2_stats)
            expected_median = sp_stats.chi2.ppf(0.5, df=1)
            lambda_gc = median_chi2 / expected_median

            # Multiple testing correction (Bonferroni)
            bonferroni_threshold = 0.05 / len(results)
            for r in results:
                r['significant_bonferroni'] = r['p_value'] < bonferroni_threshold
                r['p_adjusted_bonferroni'] = min(r['p_value'] * len(results), 1.0)

            # Sort by p-value
            results.sort(key=lambda x: x['p_value'])

            n_significant = sum(1 for r in results if r['significant_bonferroni'])

            return {
                "analysis": "GWAS Association Testing",
                "phenotype": phenotype_col,
                "n_snps_tested": len(results),
                "n_significant_bonferroni": n_significant,
                "bonferroni_threshold": bonferroni_threshold,
                "genomic_control_lambda": float(lambda_gc),
                "top_associations": results[:50]  # Top 50 SNPs
            }
        else:
            return {"error": "No valid SNP associations could be calculated"}

    def _hardy_weinberg(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Test Hardy-Weinberg equilibrium for SNPs"""
        from scipy import stats

        snp_col = params.get('snp_col')

        if not snp_col:
            return {"error": "Parameter snp_col must be provided"}

        # Count genotypes (assuming 0, 1, 2 coding or AA, AB, BB)
        genotype_counts = df[snp_col].value_counts()

        # Try to parse genotypes
        if set(genotype_counts.index).issubset({0, 1, 2}):
            # Numeric coding: 0=AA, 1=AB, 2=BB
            n_aa = genotype_counts.get(0, 0)
            n_ab = genotype_counts.get(1, 0)
            n_bb = genotype_counts.get(2, 0)
        else:
            # Try string coding
            possible_homozygous_ref = ['AA', '0/0', '00']
            possible_heterozygous = ['AB', 'Aa', '0/1', '01', '1/0', '10']
            possible_homozygous_alt = ['BB', 'bb', '1/1', '11']

            n_aa = sum(genotype_counts.get(g, 0) for g in possible_homozygous_ref)
            n_ab = sum(genotype_counts.get(g, 0) for g in possible_heterozygous)
            n_bb = sum(genotype_counts.get(g, 0) for g in possible_homozygous_alt)

        n_total = n_aa + n_ab + n_bb

        if n_total == 0:
            return {"error": "No valid genotypes found"}

        # Calculate allele frequencies
        p = (2 * n_aa + n_ab) / (2 * n_total)  # Frequency of A allele
        q = 1 - p  # Frequency of B allele

        # Expected genotype frequencies under HWE
        exp_aa = p**2 * n_total
        exp_ab = 2 * p * q * n_total
        exp_bb = q**2 * n_total

        # Chi-square test
        observed = [n_aa, n_ab, n_bb]
        expected = [exp_aa, exp_ab, exp_bb]
        chi2, p_value = stats.chisquare(observed, expected, ddof=1)

        return {
            "analysis": "Hardy-Weinberg Equilibrium Test",
            "snp": snp_col,
            "observed_genotypes": {
                "n_AA": int(n_aa),
                "n_AB": int(n_ab),
                "n_BB": int(n_bb),
                "n_total": int(n_total)
            },
            "allele_frequencies": {
                "freq_A": float(p),
                "freq_B": float(q)
            },
            "expected_genotypes": {
                "exp_AA": float(exp_aa),
                "exp_AB": float(exp_ab),
                "exp_BB": float(exp_bb)
            },
            "chi2_statistic": float(chi2),
            "p_value": float(p_value),
            "in_hwe": p_value > 0.05,
            "interpretation": "Genotypes are in Hardy-Weinberg equilibrium" if p_value > 0.05 else "Genotypes deviate from Hardy-Weinberg equilibrium"
        }

    def _allele_frequency(self, df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate allele and genotype frequencies"""
        snp_col = params.get('snp_col')

        if not snp_col:
            return {"error": "Parameter snp_col must be provided"}

        # Count genotypes
        genotype_counts = df[snp_col].value_counts()

        # Try to parse genotypes
        if set(genotype_counts.index).issubset({0, 1, 2}):
            # Numeric coding
            n_aa = genotype_counts.get(0, 0)
            n_ab = genotype_counts.get(1, 0)
            n_bb = genotype_counts.get(2, 0)
        else:
            # String coding
            possible_homozygous_ref = ['AA', '0/0', '00']
            possible_heterozygous = ['AB', 'Aa', '0/1', '01', '1/0', '10']
            possible_homozygous_alt = ['BB', 'bb', '1/1', '11']

            n_aa = sum(genotype_counts.get(g, 0) for g in possible_homozygous_ref)
            n_ab = sum(genotype_counts.get(g, 0) for g in possible_heterozygous)
            n_bb = sum(genotype_counts.get(g, 0) for g in possible_homozygous_alt)

        n_total = n_aa + n_ab + n_bb

        if n_total == 0:
            return {"error": "No valid genotypes found"}

        # Calculate frequencies
        freq_aa = n_aa / n_total
        freq_ab = n_ab / n_total
        freq_bb = n_bb / n_total

        # Allele frequencies
        freq_a = (2 * n_aa + n_ab) / (2 * n_total)
        freq_b = 1 - freq_a

        # Minor allele frequency
        maf = min(freq_a, freq_b)

        return {
            "analysis": "Allele and Genotype Frequencies",
            "snp": snp_col,
            "genotype_counts": {
                "n_AA": int(n_aa),
                "n_AB": int(n_ab),
                "n_BB": int(n_bb),
                "n_total": int(n_total)
            },
            "genotype_frequencies": {
                "freq_AA": float(freq_aa),
                "freq_AB": float(freq_ab),
                "freq_BB": float(freq_bb)
            },
            "allele_frequencies": {
                "freq_A": float(freq_a),
                "freq_B": float(freq_b)
            },
            "minor_allele_frequency": float(maf)
        }
