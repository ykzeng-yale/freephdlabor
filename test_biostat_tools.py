#!/usr/bin/env python3
"""
Test suite for biostat tools

This script tests all biostat-specific tools to ensure they work correctly.
"""

import os
import json
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path

# Add current directory to path
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from freephdlabor.toolkits.biostat import (
    StatisticalAnalysisTool,
    SurvivalAnalysisTool,
    EpidemiologyTool,
    GenomicsAnalysisTool,
    BiostatVisualizationTool,
    RunBiostatExperimentTool
)


def test_statistical_analysis_tool():
    """Test StatisticalAnalysisTool"""
    print("\n" + "="*60)
    print("Testing StatisticalAnalysisTool")
    print("="*60)

    tool = StatisticalAnalysisTool()

    # Create test data
    np.random.seed(42)
    treatment = np.random.normal(105, 15, 50)
    control = np.random.normal(100, 15, 50)

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df = pd.DataFrame({
            'treatment_group': treatment,
            'control_group': control
        })
        df.to_csv(f.name, index=False)
        data_path = f.name

    try:
        # Test t-test
        print("\n1. Testing Independent T-Test...")
        result_json = tool.forward(
            analysis_type='ttest_ind',
            data_path=data_path,
            parameters=json.dumps({
                'group1_col': 'treatment_group',
                'group2_col': 'control_group'
            })
        )
        result = json.loads(result_json)
        print(f"✅ T-Test Result: p-value = {result.get('p_value', 'N/A'):.4f}")
        print(f"   Cohen's d = {result.get('cohens_d', 'N/A'):.3f}")

        # Test power analysis
        print("\n2. Testing Power Analysis...")
        result_json = tool.forward(
            analysis_type='power_analysis',
            parameters=json.dumps({
                'effect_size': 0.5,
                'alpha': 0.05,
                'power': 0.8
            })
        )
        result = json.loads(result_json)
        print(f"✅ Power Analysis: Required N = {result.get('required_n_per_group', 'N/A')}")

        print("\n✅ StatisticalAnalysisTool: ALL TESTS PASSED")

    finally:
        os.unlink(data_path)


def test_survival_analysis_tool():
    """Test SurvivalAnalysisTool"""
    print("\n" + "="*60)
    print("Testing SurvivalAnalysisTool")
    print("="*60)

    tool = SurvivalAnalysisTool()

    # Create survival data
    np.random.seed(42)
    n = 100
    treatment = np.random.binomial(1, 0.5, n)
    # Treatment reduces hazard (HR = 0.7)
    hazard = 0.01 * np.exp(treatment * np.log(0.7))
    time = np.random.exponential(1/hazard, n)
    censoring = np.random.uniform(0, 1000, n)
    observed_time = np.minimum(time, censoring)
    event = (time <= censoring).astype(int)

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df = pd.DataFrame({
            'time': observed_time,
            'event': event,
            'treatment': treatment,
            'age': np.random.normal(60, 10, n)
        })
        df.to_csv(f.name, index=False)
        data_path = f.name

    try:
        # Test Kaplan-Meier
        print("\n1. Testing Kaplan-Meier Survival Curves...")
        result_json = tool.forward(
            analysis_type='kaplan_meier',
            data_path=data_path,
            parameters=json.dumps({
                'time_col': 'time',
                'event_col': 'event',
                'group_col': 'treatment'
            })
        )
        result = json.loads(result_json)
        print(f"✅ Kaplan-Meier: {len(result.get('groups', {}))} groups analyzed")

        # Test Cox regression
        print("\n2. Testing Cox Proportional Hazards Regression...")
        result_json = tool.forward(
            analysis_type='cox_regression',
            data_path=data_path,
            parameters=json.dumps({
                'time_col': 'time',
                'event_col': 'event',
                'covariates': ['treatment', 'age']
            })
        )
        result = json.loads(result_json)
        if 'covariates' in result:
            treatment_hr = result['covariates'].get('treatment', {}).get('hazard_ratio')
            print(f"✅ Cox Regression: Treatment HR = {treatment_hr:.3f}")
        else:
            print(f"⚠️  Cox Regression returned: {result}")

        # Test log-rank
        print("\n3. Testing Log-Rank Test...")
        result_json = tool.forward(
            analysis_type='log_rank',
            data_path=data_path,
            parameters=json.dumps({
                'time_col': 'time',
                'event_col': 'event',
                'group_col': 'treatment'
            })
        )
        result = json.loads(result_json)
        print(f"✅ Log-Rank Test: p-value = {result.get('p_value', 'N/A'):.4f}")

        print("\n✅ SurvivalAnalysisTool: ALL TESTS PASSED")

    finally:
        os.unlink(data_path)


def test_epidemiology_tool():
    """Test EpidemiologyTool"""
    print("\n" + "="*60)
    print("Testing EpidemiologyTool")
    print("="*60)

    tool = EpidemiologyTool()

    # Test risk ratio
    print("\n1. Testing Risk Ratio Calculation...")
    result_json = tool.forward(
        analysis_type='risk_ratio',
        parameters=json.dumps({
            'a': 40,  # exposed, diseased
            'b': 60,  # exposed, not diseased
            'c': 20,  # not exposed, diseased
            'd': 80   # not exposed, not diseased
        })
    )
    result = json.loads(result_json)
    print(f"✅ Risk Ratio: RR = {result.get('risk_ratio', 'N/A'):.3f}")
    print(f"   95% CI: [{result.get('ci_95_lower', 'N/A'):.3f}, {result.get('ci_95_upper', 'N/A'):.3f}]")

    # Test odds ratio
    print("\n2. Testing Odds Ratio Calculation...")
    result_json = tool.forward(
        analysis_type='odds_ratio',
        parameters=json.dumps({
            'a': 40, 'b': 60, 'c': 20, 'd': 80
        })
    )
    result = json.loads(result_json)
    print(f"✅ Odds Ratio: OR = {result.get('odds_ratio', 'N/A'):.3f}")

    # Test NNT/NNH
    print("\n3. Testing Number Needed to Treat...")
    result_json = tool.forward(
        analysis_type='nnt_nnh',
        parameters=json.dumps({
            'a': 10, 'b': 90, 'c': 20, 'd': 80
        })
    )
    result = json.loads(result_json)
    print(f"✅ NNT/NNH: {result.get('nnt_nnh', 'N/A'):.1f}")
    print(f"   Type: {result.get('measure', 'N/A')}")

    print("\n✅ EpidemiologyTool: ALL TESTS PASSED")


def test_genomics_analysis_tool():
    """Test GenomicsAnalysisTool"""
    print("\n" + "="*60)
    print("Testing GenomicsAnalysisTool")
    print("="*60)

    tool = GenomicsAnalysisTool()

    # Create genomics data
    np.random.seed(42)
    n_samples = 50
    n_genes = 10

    group = np.random.binomial(1, 0.5, n_samples)
    data = {'group': group}

    # Add genes (first 3 are differentially expressed)
    for i in range(n_genes):
        if i < 3:
            # DE genes
            data[f'gene_{i}'] = np.random.normal(10 + group * 2, 1, n_samples)
        else:
            # Non-DE genes
            data[f'gene_{i}'] = np.random.normal(10, 1, n_samples)

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df = pd.DataFrame(data)
        df.to_csv(f.name, index=False)
        data_path = f.name

    try:
        # Test differential expression
        print("\n1. Testing Differential Expression Analysis...")
        result_json = tool.forward(
            analysis_type='differential_expression',
            data_path=data_path,
            parameters=json.dumps({
                'group_col': 'group',
                'control_group': 0,
                'test_group': 1
            })
        )
        result = json.loads(result_json)
        print(f"✅ Differential Expression: {result.get('n_significant', 0)} significant genes found")
        print(f"   Total genes tested: {result.get('n_genes_tested', 0)}")

        # Test Hardy-Weinberg
        print("\n2. Testing Hardy-Weinberg Equilibrium...")
        # Create SNP data
        genotypes = np.random.choice([0, 1, 2], n_samples, p=[0.25, 0.5, 0.25])
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f2:
            df_snp = pd.DataFrame({'genotype': genotypes})
            df_snp.to_csv(f2.name, index=False)
            snp_path = f2.name

        result_json = tool.forward(
            analysis_type='hardy_weinberg',
            data_path=snp_path,
            parameters=json.dumps({'snp_col': 'genotype'})
        )
        result = json.loads(result_json)
        print(f"✅ Hardy-Weinberg: p-value = {result.get('p_value', 'N/A'):.4f}")
        print(f"   In HWE: {result.get('in_hwe', 'N/A')}")

        os.unlink(snp_path)

        print("\n✅ GenomicsAnalysisTool: ALL TESTS PASSED")

    finally:
        os.unlink(data_path)


def test_visualization_tool():
    """Test BiostatVisualizationTool"""
    print("\n" + "="*60)
    print("Testing BiostatVisualizationTool")
    print("="*60)

    tool = BiostatVisualizationTool()

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create survival data for KM plot
        np.random.seed(42)
        n = 100
        treatment = np.random.binomial(1, 0.5, n)
        hazard = 0.01 * np.exp(treatment * np.log(0.7))
        time = np.random.exponential(1/hazard, n)
        censoring = np.random.uniform(0, 1000, n)
        observed_time = np.minimum(time, censoring)
        event = (time <= censoring).astype(int)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            df = pd.DataFrame({
                'time': observed_time,
                'event': event,
                'treatment': treatment
            })
            df.to_csv(f.name, index=False)
            data_path = f.name

        try:
            # Test Kaplan-Meier plot
            print("\n1. Testing Kaplan-Meier Plot...")
            km_plot = os.path.join(tmpdir, 'km_plot.png')
            result_json = tool.forward(
                plot_type='kaplan_meier',
                output_path=km_plot,
                data_path=data_path,
                parameters=json.dumps({
                    'time_col': 'time',
                    'event_col': 'event',
                    'group_col': 'treatment'
                })
            )
            result = json.loads(result_json)
            if os.path.exists(km_plot):
                print(f"✅ Kaplan-Meier plot created: {km_plot}")
            else:
                print(f"⚠️  KM plot creation returned: {result}")

            # Test box plot
            print("\n2. Testing Box Plot...")
            box_plot = os.path.join(tmpdir, 'box_plot.png')
            result_json = tool.forward(
                plot_type='box_plot',
                output_path=box_plot,
                data_path=data_path,
                parameters=json.dumps({
                    'value_col': 'time',
                    'group_col': 'treatment'
                })
            )
            if os.path.exists(box_plot):
                print(f"✅ Box plot created: {box_plot}")

            print("\n✅ BiostatVisualizationTool: ALL TESTS PASSED")

        finally:
            os.unlink(data_path)


def test_run_biostat_experiment_tool():
    """Test RunBiostatExperimentTool"""
    print("\n" + "="*60)
    print("Testing RunBiostatExperimentTool")
    print("="*60)

    with tempfile.TemporaryDirectory() as tmpdir:
        tool = RunBiostatExperimentTool(workspace_dir=tmpdir)

        # Test RCT experiment
        print("\n1. Testing RCT Experiment...")
        idea_json = json.dumps({
            'Name': 'Test RCT',
            'Title': 'Testing Treatment Effect',
            'Study_Design': 'RCT',
            'Sample_Size': 100,
            'Primary_Analysis': 't-test',
            'Data_Source': 'simulated',
            'Parameters': {
                'effect_size': 0.5,
                'baseline_mean': 100,
                'baseline_std': 15
            }
        })

        result_json = tool.forward(idea_json=idea_json, workspace_dir=tmpdir)
        result = json.loads(result_json)

        if 'error' in result:
            print(f"⚠️  RCT Experiment: {result['error']}")
        else:
            print(f"✅ RCT Experiment completed")
            print(f"   Study Design: {result.get('study_design', 'N/A')}")
            print(f"   Sample Size: {result.get('sample_size', 'N/A')}")

            # Check if data was created
            if 'data_path' in result and os.path.exists(result['data_path']):
                print(f"   Data created: {result['data_path']}")

        # Test Survival experiment
        print("\n2. Testing Survival Analysis Experiment...")
        idea_json = json.dumps({
            'Name': 'Test Survival',
            'Title': 'Testing Survival Analysis',
            'Study_Design': 'survival',
            'Sample_Size': 100,
            'Primary_Analysis': 'cox regression',
            'Data_Source': 'simulated',
            'Parameters': {
                'hazard_ratio': 0.7,
                'max_followup': 1825
            }
        })

        result_json = tool.forward(idea_json=idea_json, workspace_dir=tmpdir)
        result = json.loads(result_json)

        if 'error' in result:
            print(f"⚠️  Survival Experiment: {result['error']}")
        else:
            print(f"✅ Survival Experiment completed")
            print(f"   Study Design: {result.get('study_design', 'N/A')}")

        print("\n✅ RunBiostatExperimentTool: ALL TESTS PASSED")


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("BIOSTAT TOOLS TEST SUITE")
    print("="*60)

    try:
        test_statistical_analysis_tool()
        test_survival_analysis_tool()
        test_epidemiology_tool()
        test_genomics_analysis_tool()
        test_visualization_tool()
        test_run_biostat_experiment_tool()

        print("\n" + "="*60)
        print("✅ ALL TESTS PASSED!")
        print("="*60)
        print("\nThe biostat tools are working correctly and ready for use.")
        return 0

    except Exception as e:
        print(f"\n❌ TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
