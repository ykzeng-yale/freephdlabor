"""
Epidemiology Tool for Biostatistics Research

Performs epidemiological calculations including:
- Risk ratios and risk differences
- Odds ratios
- Incidence rates and rate ratios
- Attributable risk
- Number needed to treat/harm
"""

from smolagents import Tool
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


class EpidemiologyTool(Tool):
    """
    Performs epidemiological calculations and measures of association.
    """

    name: str = "EpidemiologyTool"
    description: str = (
        "Performs epidemiological calculations including: "
        "risk ratios, risk differences, odds ratios, incidence rates, "
        "rate ratios, attributable risk, population attributable risk, "
        "number needed to treat (NNT), number needed to harm (NNH). "
        "Returns detailed epidemiological measures with confidence intervals."
    )

    inputs = {
        "analysis_type": {
            "type": "string",
            "description": (
                "Type of epidemiological analysis. Options: "
                "'risk_ratio' (relative risk), 'odds_ratio', 'risk_difference', "
                "'incidence_rate', 'rate_ratio', 'attributable_risk', 'nnt_nnh'"
            )
        },
        "data_path": {
            "type": "string",
            "description": "Path to CSV file with epidemiological data",
            "nullable": True
        },
        "data_json": {
            "type": "string",
            "description": "JSON string with data or 2x2 table",
            "nullable": True
        },
        "parameters": {
            "type": "string",
            "description": (
                "JSON string with analysis parameters. "
                "For 2x2 table: {'a': exposed_diseased, 'b': exposed_not_diseased, "
                "'c': not_exposed_diseased, 'd': not_exposed_not_diseased}. "
                "For rates: {'events1': n, 'person_time1': t, 'events2': n, 'person_time2': t}"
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
        Executes the specified epidemiological analysis.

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
            # Parse parameters
            params = json.loads(parameters) if parameters else {}

            # Load data if provided
            df = None
            if data_path:
                df = pd.read_csv(data_path)
            elif data_json:
                try:
                    data_dict = json.loads(data_json)
                    if isinstance(data_dict, dict) and not isinstance(list(data_dict.values())[0], list):
                        # It's already a parameter dict, not a dataframe
                        params.update(data_dict)
                    else:
                        df = pd.DataFrame(data_dict)
                except:
                    pass

            # Route to appropriate analysis
            if analysis_type == 'risk_ratio':
                result = self._risk_ratio(params)
            elif analysis_type == 'odds_ratio':
                result = self._odds_ratio(params)
            elif analysis_type == 'risk_difference':
                result = self._risk_difference(params)
            elif analysis_type == 'incidence_rate':
                result = self._incidence_rate(params)
            elif analysis_type == 'rate_ratio':
                result = self._rate_ratio(params)
            elif analysis_type == 'attributable_risk':
                result = self._attributable_risk(params)
            elif analysis_type == 'nnt_nnh':
                result = self._nnt_nnh(params)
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

    def _risk_ratio(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate risk ratio (relative risk) from 2x2 table"""
        # 2x2 table:
        #              Disease+    Disease-
        # Exposed+        a           b
        # Exposed-        c           d

        a = params.get('a')
        b = params.get('b')
        c = params.get('c')
        d = params.get('d')

        if None in [a, b, c, d]:
            return {"error": "Parameters a, b, c, d must all be provided for 2x2 table"}

        # Calculate risks
        risk_exposed = a / (a + b)
        risk_unexposed = c / (c + d)

        # Risk ratio
        rr = risk_exposed / risk_unexposed

        # 95% CI using log transformation
        se_log_rr = np.sqrt((1/a) - (1/(a+b)) + (1/c) - (1/(c+d)))
        ci_lower = np.exp(np.log(rr) - 1.96 * se_log_rr)
        ci_upper = np.exp(np.log(rr) + 1.96 * se_log_rr)

        return {
            "measure": "Risk Ratio (Relative Risk)",
            "two_by_two_table": {
                "exposed_diseased": int(a),
                "exposed_not_diseased": int(b),
                "unexposed_diseased": int(c),
                "unexposed_not_diseased": int(d)
            },
            "risk_exposed": float(risk_exposed),
            "risk_unexposed": float(risk_unexposed),
            "risk_ratio": float(rr),
            "ci_95_lower": float(ci_lower),
            "ci_95_upper": float(ci_upper),
            "significant": not (ci_lower <= 1 <= ci_upper),
            "interpretation": self._interpret_rr(rr, ci_lower, ci_upper)
        }

    def _odds_ratio(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate odds ratio from 2x2 table"""
        a = params.get('a')
        b = params.get('b')
        c = params.get('c')
        d = params.get('d')

        if None in [a, b, c, d]:
            return {"error": "Parameters a, b, c, d must all be provided for 2x2 table"}

        # Odds ratio
        or_value = (a * d) / (b * c) if (b * c) > 0 else float('inf')

        # 95% CI using log transformation
        se_log_or = np.sqrt((1/a) + (1/b) + (1/c) + (1/d))
        ci_lower = np.exp(np.log(or_value) - 1.96 * se_log_or)
        ci_upper = np.exp(np.log(or_value) + 1.96 * se_log_or)

        return {
            "measure": "Odds Ratio",
            "two_by_two_table": {
                "exposed_diseased": int(a),
                "exposed_not_diseased": int(b),
                "unexposed_diseased": int(c),
                "unexposed_not_diseased": int(d)
            },
            "odds_exposed": float(a / b) if b > 0 else float('inf'),
            "odds_unexposed": float(c / d) if d > 0 else float('inf'),
            "odds_ratio": float(or_value),
            "ci_95_lower": float(ci_lower),
            "ci_95_upper": float(ci_upper),
            "significant": not (ci_lower <= 1 <= ci_upper),
            "interpretation": self._interpret_or(or_value, ci_lower, ci_upper)
        }

    def _risk_difference(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate risk difference (attributable risk in exposed)"""
        a = params.get('a')
        b = params.get('b')
        c = params.get('c')
        d = params.get('d')

        if None in [a, b, c, d]:
            return {"error": "Parameters a, b, c, d must all be provided for 2x2 table"}

        # Calculate risks
        risk_exposed = a / (a + b)
        risk_unexposed = c / (c + d)

        # Risk difference
        rd = risk_exposed - risk_unexposed

        # 95% CI
        se_rd = np.sqrt((risk_exposed * (1 - risk_exposed) / (a + b)) +
                       (risk_unexposed * (1 - risk_unexposed) / (c + d)))
        ci_lower = rd - 1.96 * se_rd
        ci_upper = rd + 1.96 * se_rd

        return {
            "measure": "Risk Difference (Attributable Risk)",
            "risk_exposed": float(risk_exposed),
            "risk_unexposed": float(risk_unexposed),
            "risk_difference": float(rd),
            "risk_difference_percent": float(rd * 100),
            "ci_95_lower": float(ci_lower),
            "ci_95_upper": float(ci_upper),
            "significant": not (ci_lower <= 0 <= ci_upper),
            "interpretation": f"The absolute risk increases by {abs(rd)*100:.2f}% in exposed group" if rd > 0 else f"The absolute risk decreases by {abs(rd)*100:.2f}% in exposed group"
        }

    def _incidence_rate(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate incidence rate"""
        events = params.get('events')
        person_time = params.get('person_time')
        multiplier = params.get('multiplier', 1000)

        if None in [events, person_time]:
            return {"error": "Parameters 'events' and 'person_time' must be provided"}

        rate = (events / person_time) * multiplier

        # 95% CI assuming Poisson distribution
        ci_lower = (np.sqrt(events) - 1.96)**2 / person_time * multiplier if events > 0 else 0
        ci_upper = (np.sqrt(events) + 1.96)**2 / person_time * multiplier

        return {
            "measure": "Incidence Rate",
            "events": int(events),
            "person_time": float(person_time),
            "incidence_rate": float(rate),
            "rate_per": int(multiplier),
            "ci_95_lower": float(ci_lower),
            "ci_95_upper": float(ci_upper)
        }

    def _rate_ratio(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate rate ratio (incidence rate ratio)"""
        events1 = params.get('events1')
        person_time1 = params.get('person_time1')
        events2 = params.get('events2')
        person_time2 = params.get('person_time2')

        if None in [events1, person_time1, events2, person_time2]:
            return {"error": "Parameters events1, person_time1, events2, person_time2 must all be provided"}

        rate1 = events1 / person_time1
        rate2 = events2 / person_time2

        rate_ratio = rate1 / rate2 if rate2 > 0 else float('inf')

        # 95% CI using log transformation
        se_log_rr = np.sqrt((1/events1) + (1/events2)) if events1 > 0 and events2 > 0 else 0
        ci_lower = np.exp(np.log(rate_ratio) - 1.96 * se_log_rr) if se_log_rr > 0 else 0
        ci_upper = np.exp(np.log(rate_ratio) + 1.96 * se_log_rr) if se_log_rr > 0 else float('inf')

        return {
            "measure": "Rate Ratio (Incidence Rate Ratio)",
            "group1_rate": float(rate1),
            "group1_events": int(events1),
            "group1_person_time": float(person_time1),
            "group2_rate": float(rate2),
            "group2_events": int(events2),
            "group2_person_time": float(person_time2),
            "rate_ratio": float(rate_ratio),
            "ci_95_lower": float(ci_lower),
            "ci_95_upper": float(ci_upper),
            "significant": not (ci_lower <= 1 <= ci_upper)
        }

    def _attributable_risk(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate attributable risk and population attributable risk"""
        a = params.get('a')
        b = params.get('b')
        c = params.get('c')
        d = params.get('d')

        if None in [a, b, c, d]:
            return {"error": "Parameters a, b, c, d must all be provided for 2x2 table"}

        # Calculate risks
        risk_exposed = a / (a + b)
        risk_unexposed = c / (c + d)

        # Attributable risk in exposed (risk difference)
        ar_exposed = risk_exposed - risk_unexposed

        # Attributable risk percent in exposed
        ar_percent = (ar_exposed / risk_exposed) * 100 if risk_exposed > 0 else 0

        # Population attributable risk
        total_diseased = a + c
        total_population = a + b + c + d
        overall_risk = total_diseased / total_population
        par = overall_risk - risk_unexposed

        # Population attributable risk percent
        par_percent = (par / overall_risk) * 100 if overall_risk > 0 else 0

        # Prevalence of exposure
        prevalence_exposure = (a + b) / total_population

        return {
            "measure": "Attributable Risk",
            "attributable_risk_exposed": float(ar_exposed),
            "attributable_risk_percent_exposed": float(ar_percent),
            "population_attributable_risk": float(par),
            "population_attributable_risk_percent": float(par_percent),
            "prevalence_of_exposure": float(prevalence_exposure),
            "interpretation": f"{ar_percent:.1f}% of disease in exposed group is attributable to the exposure. {par_percent:.1f}% of disease in total population is attributable to the exposure."
        }

    def _nnt_nnh(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate Number Needed to Treat (NNT) or Number Needed to Harm (NNH)"""
        a = params.get('a')
        b = params.get('b')
        c = params.get('c')
        d = params.get('d')

        if None in [a, b, c, d]:
            return {"error": "Parameters a, b, c, d must all be provided for 2x2 table"}

        # Calculate risks
        risk_exposed = a / (a + b)
        risk_unexposed = c / (c + d)

        # Risk difference (absolute risk reduction/increase)
        rd = risk_exposed - risk_unexposed

        # NNT/NNH
        nnt = 1 / abs(rd) if rd != 0 else float('inf')

        # Determine if beneficial or harmful
        is_beneficial = rd < 0  # Exposure reduces risk
        measure_name = "Number Needed to Treat (NNT)" if is_beneficial else "Number Needed to Harm (NNH)"

        # 95% CI for risk difference
        se_rd = np.sqrt((risk_exposed * (1 - risk_exposed) / (a + b)) +
                       (risk_unexposed * (1 - risk_unexposed) / (c + d)))
        rd_ci_lower = rd - 1.96 * se_rd
        rd_ci_upper = rd + 1.96 * se_rd

        # CI for NNT/NNH
        nnt_ci_lower = 1 / abs(rd_ci_upper) if rd_ci_upper != 0 else float('inf')
        nnt_ci_upper = 1 / abs(rd_ci_lower) if rd_ci_lower != 0 else float('inf')

        return {
            "measure": measure_name,
            "nnt_nnh": float(nnt),
            "ci_95_lower": float(nnt_ci_lower),
            "ci_95_upper": float(nnt_ci_upper),
            "risk_difference": float(rd),
            "is_beneficial": is_beneficial,
            "interpretation": f"Need to treat {int(np.ceil(nnt))} patients to prevent 1 event" if is_beneficial else f"1 in {int(np.ceil(nnt))} patients will be harmed by the exposure"
        }

    def _interpret_rr(self, rr: float, ci_lower: float, ci_upper: float) -> str:
        """Interpret risk ratio"""
        if ci_lower <= 1 <= ci_upper:
            return f"RR = {rr:.2f} (95% CI: {ci_lower:.2f}-{ci_upper:.2f}). No significant association."
        elif rr > 1:
            return f"RR = {rr:.2f} (95% CI: {ci_lower:.2f}-{ci_upper:.2f}). Exposure significantly increases risk by {(rr-1)*100:.1f}%."
        else:
            return f"RR = {rr:.2f} (95% CI: {ci_lower:.2f}-{ci_upper:.2f}). Exposure significantly decreases risk by {(1-rr)*100:.1f}%."

    def _interpret_or(self, or_value: float, ci_lower: float, ci_upper: float) -> str:
        """Interpret odds ratio"""
        if ci_lower <= 1 <= ci_upper:
            return f"OR = {or_value:.2f} (95% CI: {ci_lower:.2f}-{ci_upper:.2f}). No significant association."
        elif or_value > 1:
            return f"OR = {or_value:.2f} (95% CI: {ci_lower:.2f}-{ci_upper:.2f}). Exposure significantly associated with {(or_value-1)*100:.1f}% higher odds of disease."
        else:
            return f"OR = {or_value:.2f} (95% CI: {ci_lower:.2f}-{ci_upper:.2f}). Exposure significantly associated with {(1-or_value)*100:.1f}% lower odds of disease."
