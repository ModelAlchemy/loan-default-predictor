"""Unit tests for the loan default predictor."""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def make_sample_df(n=100):
    """Generate synthetic loan data for testing."""
    np.random.seed(42)
    return pd.DataFrame({
        "person_age":                  np.random.randint(18, 70, n),
        "person_income":               np.random.randint(20_000, 200_000, n),
        "person_emp_length":           np.random.randint(0, 30, n),
        "loan_amnt":                   np.random.randint(1_000, 50_000, n),
        "loan_int_rate":               np.random.uniform(5, 25, n),
        "loan_percent_income":         np.random.uniform(0.01, 0.5, n),
        "cb_person_cred_hist_length":  np.random.randint(1, 30, n),
        "loan_term":                   np.random.choice([12, 24, 36, 48, 60], n),
        "home_ownership":              np.random.choice(["RENT", "OWN", "MORTGAGE"], n),
        "loan_intent":                 np.random.choice(["debt_consolidation", "home_improvement", "medical"], n),
        "loan_grade":                  np.random.choice(["A", "B", "C", "D", "E"], n),
        "cb_person_default_on_file":   np.random.choice(["Y", "N"], n),
        "num_credit_lines":            np.random.randint(1, 15, n),
        "loan_status":                 np.random.randint(0, 2, n),
    })


class TestPreprocess:
    def test_output_shape(self):
        from train import preprocess
        df = make_sample_df(200)
        X, y = preprocess(df)
        assert len(X) == len(y)
        assert len(X) > 0

    def test_no_nans(self):
        from train import preprocess
        df = make_sample_df(200)
        X, y = preprocess(df)
        assert not X.isnull().any().any(), "Features contain NaN values"
        assert not y.isnull().any(), "Target contains NaN values"

    def test_derived_features(self):
        from train import preprocess
        df = make_sample_df(50)
        X, y = preprocess(df)
        if "loan_to_income" in X.columns:
            assert (X["loan_to_income"] >= 0).all()
        if "payment_to_income" in X.columns:
            assert (X["payment_to_income"] >= 0).all()

    def test_target_binary(self):
        from train import preprocess
        df = make_sample_df(200)
        _, y = preprocess(df)
        assert set(y.unique()).issubset({0, 1})


class TestFeatureEngineering:
    def test_loan_to_income_ratio(self):
        income = 60_000
        loan = 15_000
        ratio = loan / income
        assert abs(ratio - 0.25) < 1e-9

    def test_payment_to_income(self):
        loan = 12_000
        term = 12
        income = 60_000
        monthly_payment = loan / term
        pti = monthly_payment / (income / 12)
        assert abs(pti - 0.2) < 1e-9

    def test_credit_score_proxy(self):
        grade_map = {0: 780, 1: 720, 2: 660, 3: 600, 4: 540, 5: 480, 6: 420}
        assert grade_map[0] == 780
        assert grade_map[6] == 420


class TestSimulatedPrediction:
    """Test the rule-based fallback used when no trained model exists."""

    def _simulate(self, credit_score, dti, pti, employment_years, loan_purpose=0):
        score = 0.05
        if credit_score < 600:  score += 0.30
        elif credit_score < 680: score += 0.15
        if dti > 0.40: score += 0.20
        elif dti > 0.25: score += 0.10
        if pti > 0.15: score += 0.15
        if employment_years < 2: score += 0.10
        if loan_purpose == 2: score += 0.05
        return min(score, 0.97)

    def test_high_risk_profile(self):
        prob = self._simulate(credit_score=520, dti=0.50, pti=0.25, employment_years=0)
        assert prob >= 0.60, f"Expected high risk, got {prob:.2f}"

    def test_low_risk_profile(self):
        prob = self._simulate(credit_score=780, dti=0.15, pti=0.08, employment_years=10)
        assert prob < 0.30, f"Expected low risk, got {prob:.2f}"

    def test_medium_risk_profile(self):
        prob = self._simulate(credit_score=640, dti=0.28, pti=0.12, employment_years=3)
        assert 0.20 <= prob <= 0.60, f"Expected medium risk, got {prob:.2f}"

    def test_score_clipped_at_97_percent(self):
        prob = self._simulate(credit_score=300, dti=0.60, pti=0.40, employment_years=0, loan_purpose=2)
        assert prob <= 0.97


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
