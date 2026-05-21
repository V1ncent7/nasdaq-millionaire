"""Tests for sector-relative P/E scoring and regime weights in quant_score.py."""
import pytest
from src.data.quant_score import _score_pe_value, SECTOR_MEDIAN_PE, REGIME_TECH_FUND_WEIGHTS
from src.data.quant_score import ScoringThresholds


class TestSectorRelativePE:

    def setup_method(self):
        self.thr = ScoringThresholds()

    def test_cheap_relative_to_sector(self):
        # Tech P/E=15 vs median=28 → ratio~0.54 → 85
        score = _score_pe_value(15.0, sector="Technology", thr=self.thr)
        assert score == 85.0

    def test_expensive_relative_to_sector(self):
        # Tech P/E=50 vs median=28 → ratio~1.79 → 20
        score = _score_pe_value(50.0, sector="Technology", thr=self.thr)
        assert score == 20.0

    def test_fair_value_relative_to_sector(self):
        # Tech P/E=28 vs median=28 → ratio=1.0 → 60 (slightly above 0.8 cutoff)
        # ratio=1.0 is in [0.8, 1.0) range → 60
        score = _score_pe_value(27.9, sector="Technology", thr=self.thr)
        assert score == 60.0

    def test_same_pe_scores_differently_by_sector(self):
        # P/E=20 is cheap for tech (median=28) but expensive for energy (median=12)
        tech_score = _score_pe_value(20.0, sector="Technology", thr=self.thr)
        energy_score = _score_pe_value(20.0, sector="Energy", thr=self.thr)
        assert tech_score > energy_score

    def test_unknown_sector_uses_absolute_fallback(self):
        score = _score_pe_value(10.0, sector="Unknown Sector", thr=self.thr)
        # pe_cheap default=15 → pe=10 < pe_cheap → 80
        assert score == 80.0

    def test_none_sector_uses_absolute_fallback(self):
        score = _score_pe_value(30.0, sector=None, thr=self.thr)
        # pe_fair=25, pe_exp=50. pe=30 is between (pe_fair+pe_exp)/2=37.5 and pe_exp=50?
        # No: 30 < 37.5, so falls in the pe < (pe_fair+pe_exp)/2 bucket → 50
        assert score == 50.0

    def test_all_sectors_defined(self):
        """Ensure all major GICS sector names are covered."""
        required = {
            "Technology", "Healthcare", "Financial Services", "Consumer Cyclical",
            "Communication Services", "Industrials", "Consumer Defensive",
            "Energy", "Utilities", "Real Estate", "Basic Materials",
        }
        assert required.issubset(set(SECTOR_MEDIAN_PE.keys()))


class TestRegimeWeights:

    def test_bull_regime_favours_technical(self):
        tech_w, fund_w = REGIME_TECH_FUND_WEIGHTS["low_vol_bull"]
        assert tech_w > fund_w

    def test_bear_regime_favours_fundamental(self):
        tech_w, fund_w = REGIME_TECH_FUND_WEIGHTS["high_vol_bear"]
        assert fund_w > tech_w

    def test_weights_sum_to_one(self):
        for regime, (tw, fw) in REGIME_TECH_FUND_WEIGHTS.items():
            assert abs(tw + fw - 1.0) < 1e-9, f"{regime}: weights don't sum to 1"

    def test_all_required_regimes_present(self):
        for key in ("low_vol_bull", "high_vol_bull", "low_vol_bear", "high_vol_bear", "bull", "bear"):
            assert key in REGIME_TECH_FUND_WEIGHTS
