"""LightGBM-based stock direction predictor.

Loads a pre-trained LightGBM model from disk and runs inference using
Alpha158-inspired features. When no model file is present (cold start),
returns a neutral score without raising errors so the rest of the pipeline
is unaffected.

Typical usage:
    predictor = LGBMPredictor()
    ml_score = predictor.predict("AAPL", ohlcv_df)
    # ml_score.model_available is False until train_ml_model.py has been run
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..data.alpha_features import (
    compute_alpha_features, build_mkt_context_series, MKT_FEATURE_NAMES,
    build_fund_daily, get_fund_features_for_date, FUND_FEATURE_NAMES,
    build_enrichment_features, ENRICHMENT_FEATURE_NAMES,
    populate_peer_ranks, XSEC_FEATURE_NAMES,
)
from ..data.models import MLScore

logger = logging.getLogger(__name__)

# Default model locations relative to the project root
_DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "lgbm_alpha158.pkl"
_ENSEMBLE_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "lgbm_ensemble.pkl"


class LGBMPredictor:
    """Wraps a trained LightGBM binary classifier for stock direction prediction.

    Supports both single-horizon models (lgbm_alpha158.pkl) and multi-horizon
    ensemble models (lgbm_ensemble.pkl). If ensemble model exists it is preferred.

    The model is trained externally via scripts/train_ml_model.py and stored at
    `model_path`. If the file does not exist this class functions as a no-op
    predictor (model_available=False, score=50.0).
    """

    def __init__(self, model_path: Optional[str | Path] = None, min_bars: int = 120):
        if model_path is not None:
            self.model_path = Path(model_path)
        elif _ENSEMBLE_MODEL_PATH.exists():
            self.model_path = _ENSEMBLE_MODEL_PATH
        else:
            self.model_path = _DEFAULT_MODEL_PATH
        self.min_bars = min_bars
        self._model = None
        self._qt = None          # Optional QuantileTransformer saved during training
        self._metadata: dict = {}
        # Ensemble support: {hold_days: {model, qt, feature_names}}
        self._horizons: dict[int, dict] = {}
        self._ensemble_weights: dict[int, float] = {}
        self._spy_df: Optional[pd.DataFrame] = None
        self._spy_fetched_date: Optional[object] = None
        self._fund_cache: dict[str, tuple[Optional[pd.DataFrame], object]] = {}  # sym -> (df, date)
        self._enrichment_cache: dict[str, tuple[dict, object]] = {}  # sym -> (feats, date)
        self._macro_data = None
        self._macro_fetched_date: Optional[object] = None
        self._load_model()
        self._refresh_spy()

    # ── Model loading ──────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        """Attempt to load model from disk. Supports single and ensemble payloads."""
        if not self.model_path.exists():
            logger.debug(f"ML model not found at {self.model_path} — predictor in no-op mode")
            return
        try:
            # Use a compat unpickler that remaps numpy._core → numpy.core
            # so models pickled with numpy 2.x can load on numpy 1.x.
            class _NumpyCompat(pickle.Unpickler):
                def find_class(self, module, name):
                    if module.startswith("numpy._core"):
                        module = module.replace("numpy._core", "numpy.core")
                    return super().find_class(module, name)

            with open(self.model_path, "rb") as f:
                payload = _NumpyCompat(f).load()
            if not isinstance(payload, dict):
                # Legacy: raw LGBMClassifier object
                self._model = payload
                self._qt = None
                self._model_features = None
                logger.info(f"ML model loaded (legacy format) from {self.model_path}")
                return

            # Ensemble model: {"horizons": {5: ..., 20: ..., 60: ...}, ...}
            if "horizons" in payload:
                self._horizons = payload["horizons"]
                self._ensemble_weights = payload.get("ensemble_weights", {})
                self._metadata = {k: v for k, v in payload.items()
                                  if k not in ("horizons", "ensemble_weights")}
                # Use 20d (or first available) as the canonical single model for backward compat
                canonical_h = 20 if 20 in self._horizons else next(iter(self._horizons))
                h = self._horizons[canonical_h]
                self._model = h.get("model")
                self._qt = h.get("quantile_transformer")
                self._pred_scaler = h.get("pred_scaler")
                self._platt_scaler = h.get("platt_scaler")
                self._model_features = h.get("feature_names")
                self._is_regressor = not hasattr(self._model, "predict_proba")
                logger.info(
                    f"Ensemble model loaded from {self.model_path} "
                    f"(horizons={sorted(self._horizons)}, "
                    f"version={self._metadata.get('version', 'unknown')}, "
                    f"regressor={self._is_regressor}, "
                    f"trained_on={self._metadata.get('trained_date', 'unknown')})"
                )
            else:
                # Single-horizon model
                self._model = payload.get("model")
                self._qt = payload.get("quantile_transformer")
                self._pred_scaler = payload.get("pred_scaler")
                self._platt_scaler = payload.get("platt_scaler")
                self._model_features = payload.get("feature_names")
                self._is_regressor = not hasattr(self._model, "predict_proba")
                self._metadata = {k: v for k, v in payload.items()
                                  if k not in ("model", "quantile_transformer", "feature_names", "pred_scaler")}
                logger.info(
                    f"ML model loaded from {self.model_path} "
                    f"(version={self._metadata.get('version', 'unknown')}, "
                    f"regressor={self._is_regressor}, "
                    f"trained_on={self._metadata.get('trained_date', 'unknown')})"
                )
        except Exception as e:
            logger.warning(f"Failed to load ML model from {self.model_path}: {e}")
            self._model = None

    def _refresh_spy(self) -> None:
        """Fetch (or refresh) SPY history for market context. Cached once per day."""
        from datetime import date
        today = date.today()
        if self._spy_fetched_date == today and self._spy_df is not None:
            return
        try:
            import yfinance as yf
            self._spy_df = yf.download("SPY", period="2y", auto_adjust=True, progress=False)
            self._spy_fetched_date = today
            logger.debug(f"SPY context loaded: {len(self._spy_df)} bars")
        except Exception as e:
            logger.debug(f"SPY fetch failed — MKT_* features will be neutral: {e}")
            self._spy_df = None

    def _get_fund_context(self, symbol: str) -> dict[str, float]:
        """Return fundamental features for symbol, fetched once per day per symbol."""
        from datetime import date
        today = date.today()
        cached_df, cached_date = self._fund_cache.get(symbol, (None, None))
        if cached_date != today or cached_df is None:
            fund_df = build_fund_daily(symbol, years=8)
            self._fund_cache[symbol] = (fund_df, today)
            cached_df = fund_df
        today_str = str(today)
        return get_fund_features_for_date(cached_df, today_str)

    def _get_enrichment_features(self, symbol: str, current_price: float) -> dict[str, float]:
        """Return enrichment features (macro, options, analyst) for symbol, cached daily."""
        from datetime import date
        today = date.today()
        cached_feats, cached_date = self._enrichment_cache.get(symbol, (None, None))
        if cached_date == today and cached_feats is not None:
            return cached_feats

        options = None
        analyst = None
        macro = None

        # Fetch macro data (shared across all symbols, cached daily)
        if self._macro_fetched_date != today:
            try:
                from ..data.macro import MacroDataFetcher
                macro_fetcher = MacroDataFetcher()
                self._macro_data = macro_fetcher.fetch_macro_data()
                self._macro_fetched_date = today
            except Exception as e:
                logger.debug(f"Macro fetch failed: {e}")
                self._macro_data = None
                self._macro_fetched_date = today
        macro = self._macro_data

        try:
            from ..data.options import OptionsDataFetcher
            options = OptionsDataFetcher().fetch(symbol)
        except Exception as e:
            logger.debug(f"{symbol}: options fetch failed: {e}")

        try:
            from ..data.analyst import AnalystIntelligenceFetcher
            analyst = AnalystIntelligenceFetcher().fetch(symbol)
        except Exception as e:
            logger.debug(f"{symbol}: analyst fetch failed: {e}")

        feats = build_enrichment_features(
            options=options, analyst=analyst, macro=macro,
            current_price=current_price,
        )
        self._enrichment_cache[symbol] = (feats, today)
        return feats

    @property
    def model_available(self) -> bool:
        return self._model is not None

    @property
    def model_version(self) -> str:
        return self._metadata.get("version", "unknown")

    def _run_horizon_model(
        self, h: dict, features: pd.Series, mkt_ctx: pd.Series,
        fund_ctx: dict, enrichment_ctx: dict,
    ) -> float:
        """Run inference for one horizon sub-model. Returns prob_up [0, 1]."""
        model = h["model"]
        qt = h.get("quantile_transformer")
        feat_names = h.get("feature_names")

        feats = features.copy()
        feats.update(mkt_ctx)
        feats.update(fund_ctx)
        feats.update(enrichment_ctx)
        # Recompute interaction terms with populated base features
        feats["IX_RSI_x_ATR"] = feats.get("RSI14", 0) * feats.get("ATR_PCT", 0)
        feats["IX_MOM_x_VOL"] = feats.get("MOM_12_1", 0) * feats.get("STD_60", 0)
        feats["IX_MKT_x_BETA"] = feats.get("MKT_ROC_60", 0) * feats.get("BETA_60", 0)
        feats["IX_VALUE_x_GROWTH"] = feats.get("FUND_NET_MARGIN", 0) * feats.get("FUND_REV_GROWTH", 0)
        feats["IX_FLOW_x_MOM"] = feats.get("VMA_5", 0) * feats.get("ROC_20", 0)

        X = feats.to_frame().T
        if feat_names and len(feat_names) != len(X.columns):
            X = X.reindex(columns=feat_names, fill_value=0.0)

        if qt is not None:
            X_full = feats.to_frame().T
            X_full = pd.DataFrame(qt.transform(X_full), columns=X_full.columns)
            if feat_names:
                X = X_full.reindex(columns=feat_names, fill_value=0.0)
            else:
                X = X_full

        is_regressor = not hasattr(model, "predict_proba")
        pred_scaler = h.get("pred_scaler")
        platt_scaler = h.get("platt_scaler")
        if is_regressor:
            raw_pred = float(model.predict(X)[0])
            # Platt scaler (calibrated probability) preferred over QuantileTransformer
            if platt_scaler is not None:
                prob_up = float(platt_scaler.predict_proba([[raw_pred]])[0][1])
            elif pred_scaler is not None:
                prob_up = float(pred_scaler.transform([[raw_pred]])[0][0])
            else:
                prob_up = float(1 / (1 + np.exp(-raw_pred * 10)))
        else:
            proba = model.predict_proba(X)[0]
            prob_up = float(proba[1])
        return prob_up

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(
        self,
        symbol: str,
        history_df: pd.DataFrame,
        precomputed_features: Optional[pd.Series] = None,
    ) -> MLScore:
        """Compute an ML score (0-100) for the given symbol using OHLCV history.

        Args:
            symbol: Ticker symbol (for logging / output only).
            history_df: OHLCV DataFrame with at least `min_bars` rows.
            precomputed_features: Optional pre-computed feature Series. When
                supplied, step 1 is skipped and these features are used as-is.
                This is how `predict_batch` injects cross-sectional PEER_*_RANK
                values computed from the batch (fixing the train/serve skew
                where single-symbol inference fell back to the neutral 0.5
                default while the model learned from real training ranks).

        Returns:
            MLScore with:
              - ml_score: 0-100 (50 = neutral / no model)
              - predicted_direction: "UP", "DOWN", or "NEUTRAL"
              - probability_up: raw probability [0, 1]
              - features_computed: True if Alpha158 features were computed
              - model_available: True if a trained model was loaded
        """
        # ── Step 1: Compute Alpha158 features ─────────────────────────────────
        if precomputed_features is not None:
            features = precomputed_features
        else:
            features = compute_alpha_features(history_df, min_bars=self.min_bars)

        if features is None:
            logger.debug(f"{symbol}: insufficient history for ML features")
            return MLScore(
                symbol=symbol,
                ml_score=50.0,
                predicted_direction="NEUTRAL",
                probability_up=0.5,
                features_computed=False,
                model_available=False,
                model_version="none",
            )

        features_computed = True

        # ── Step 2: Early return if no model ──────────────────────────────────
        if not self.model_available:
            return MLScore(
                symbol=symbol,
                ml_score=50.0,
                predicted_direction="NEUTRAL",
                probability_up=0.5,
                features_computed=features_computed,
                model_available=False,
                model_version="none",
            )

        # ── Step 3: Run inference ──────────────────────────────────────────────
        try:
            # Prepare shared context (SPY regime + fundamentals + enrichment)
            self._refresh_spy()
            mkt_ctx = build_mkt_context_series(self._spy_df)
            fund_ctx = self._get_fund_context(symbol)

            # Get current price for enrichment features
            current_price = 0.0
            try:
                current_price = float(history_df["Close"].iloc[-1])
            except Exception:
                pass
            enrichment_ctx = self._get_enrichment_features(symbol, current_price)

            if self._horizons:
                # ── Ensemble: regime-adaptive weighted average across horizons ──
                # In high-volatility regimes, shift weight toward short-term horizons
                # (mean-reversion dominates); in calm markets, favour longer horizons
                # (momentum/quality persist). VIX proxy: MKT_VOL_20 feature.
                regime_weights = dict(self._ensemble_weights)
                vix_proxy = float(enrichment_ctx.get("MACRO_VIX", 0.0))
                if vix_proxy == 0.0:
                    vix_proxy = float(mkt_ctx.get("MKT_VOL_20", 0.0)) * 100  # daily vol → VIX-like

                if vix_proxy > 0:
                    # Smooth sigmoid transitions instead of hard cutoffs.
                    # crisis_w ∈ [0, 1]: 0 at VIX=10, 0.5 at VIX=25, ~1 at VIX=45+
                    import math
                    crisis_w = 1.0 / (1.0 + math.exp(-(vix_proxy - 25.0) / 4.0))
                    calm_w = 1.0 - crisis_w

                    trained = self._ensemble_weights
                    horizons_sorted = sorted(self._horizons.keys())

                    # Load per-regime weights from model payload, or use defaults
                    stored_regime_weights = self._metadata.get("regime_weights", {})
                    if stored_regime_weights:
                        # Use empirically optimized regime weights
                        crisis_targets = {
                            int(k): v
                            for k, v in stored_regime_weights.get("crisis", {}).items()
                        }
                        calm_targets = {
                            int(k): v
                            for k, v in stored_regime_weights.get("normal", trained).items()
                        }
                    else:
                        # Default fallback: 60/30/10 for crisis, trained weights for calm
                        crisis_targets = {}
                        for i, h in enumerate(horizons_sorted):
                            if i == 0:
                                crisis_targets[h] = 0.60
                            elif i == 1:
                                crisis_targets[h] = 0.30
                            else:
                                crisis_targets[h] = 0.10
                        calm_targets = dict(trained)

                    regime_weights = {
                        h: calm_w * calm_targets.get(h, 1.0 / len(self._horizons))
                           + crisis_w * crisis_targets.get(h, 1.0 / len(self._horizons))
                        for h in self._horizons
                    }
                    # Normalise so weights sum to 1
                    total_w = sum(regime_weights.values())
                    if total_w > 0:
                        regime_weights = {h: w / total_w for h, w in regime_weights.items()}
                    logger.debug(
                        f"{symbol}: vix_proxy={vix_proxy:.1f} crisis_w={crisis_w:.2f} "
                        f"regime_weights={regime_weights}"
                    )

                default_weight = 1.0 / len(self._horizons)
                weighted_sum = 0.0
                weight_total = 0.0
                horizon_probs: list[float] = []  # V6: collect per-horizon probs for uncertainty
                for hdays, h_payload in self._horizons.items():
                    try:
                        p_up = self._run_horizon_model(h_payload, features, mkt_ctx, fund_ctx, enrichment_ctx)
                        horizon_probs.append(p_up)
                        w = regime_weights.get(hdays, default_weight)
                        weighted_sum += p_up * w
                        weight_total += w
                    except Exception as he:
                        logger.debug(f"{symbol}: {hdays}d horizon inference failed: {he}")
                prob_up = weighted_sum / weight_total if weight_total > 0 else 0.5
                logger.debug(f"{symbol}: regime_vix={vix_proxy:.1f} weights={regime_weights}")
            else:
                # ── Single model ───────────────────────────────────────────────
                features.update(mkt_ctx)
                features.update(fund_ctx)
                features.update(enrichment_ctx)
                # Recompute interaction terms
                features["IX_RSI_x_ATR"] = features.get("RSI14", 0) * features.get("ATR_PCT", 0)
                features["IX_MOM_x_VOL"] = features.get("MOM_12_1", 0) * features.get("STD_60", 0)
                features["IX_MKT_x_BETA"] = features.get("MKT_ROC_60", 0) * features.get("BETA_60", 0)
                features["IX_VALUE_x_GROWTH"] = features.get("FUND_NET_MARGIN", 0) * features.get("FUND_REV_GROWTH", 0)
                features["IX_FLOW_x_MOM"] = features.get("VMA_5", 0) * features.get("ROC_20", 0)

                X = features.to_frame().T
                if self._model_features and len(self._model_features) != len(X.columns):
                    X = X.reindex(columns=self._model_features, fill_value=0.0)

                if self._qt is not None:
                    X_full = features.to_frame().T
                    X_full = pd.DataFrame(self._qt.transform(X_full), columns=X_full.columns)
                    if self._model_features:
                        X = X_full.reindex(columns=self._model_features, fill_value=0.0)
                    else:
                        X = X_full

                if self._is_regressor:
                    raw_pred = float(self._model.predict(X)[0])
                    if self._platt_scaler is not None:
                        prob_up = float(self._platt_scaler.predict_proba([[raw_pred]])[0][1])
                    elif self._pred_scaler is not None:
                        prob_up = float(self._pred_scaler.transform([[raw_pred]])[0][0])
                    else:
                        prob_up = float(1 / (1 + np.exp(-raw_pred * 10)))
                else:
                    proba = self._model.predict_proba(X)[0]
                    prob_up = float(proba[1])

            # Convert probability to 0-100 score
            # 0.5 → 50, 1.0 → 100, 0.0 → 0
            ml_score = round(prob_up * 100, 1)

            if prob_up >= 0.55:
                direction = "UP"
            elif prob_up <= 0.45:
                direction = "DOWN"
            else:
                direction = "NEUTRAL"

            logger.debug(
                f"{symbol}: ML score={ml_score:.1f} prob_up={prob_up:.3f} dir={direction}"
            )

            # V6: Prediction uncertainty (std across horizon predictions)
            prediction_uncertainty = 0.0
            if 'horizon_probs' in dir() and len(horizon_probs) >= 2:
                prediction_uncertainty = float(np.std(horizon_probs))

            # V6: Residual alpha (remove market beta contribution from signal)
            residual_alpha = None
            mkt_roc_20 = mkt_ctx.get("MKT_ROC_20", 0.0)
            beta_60 = features.get("BETA_60", 1.0)
            if mkt_roc_20 != 0:
                market_beta_contrib = beta_60 * mkt_roc_20
                residual_alpha = round(ml_score - 50 - market_beta_contrib * 20, 2)

            return MLScore(
                symbol=symbol,
                ml_score=ml_score,
                predicted_direction=direction,
                probability_up=round(prob_up, 4),
                features_computed=features_computed,
                model_available=True,
                model_version=self.model_version,
                prediction_uncertainty=round(prediction_uncertainty, 4),
                residual_alpha_score=residual_alpha,
            )

        except Exception as e:
            logger.warning(f"{symbol}: ML inference failed: {e}")
            return MLScore(
                symbol=symbol,
                ml_score=50.0,
                predicted_direction="NEUTRAL",
                probability_up=0.5,
                features_computed=features_computed,
                model_available=True,
                model_version=self.model_version,
            )

    def predict_batch(
        self,
        history_dict: dict[str, pd.DataFrame],
        cross_sectional_rank: bool = True,
        sector_map: Optional[dict[str, str]] = None,
    ) -> dict[str, MLScore]:
        """Predict ML scores for multiple symbols with optional cross-sectional ranking.

        Two cross-sectional corrections are applied:

        1. **PEER_*_RANK injection (input side)** — feature computation runs
           via `compute_alpha_features_batch`, which populates PEER_MOM_RANK /
           PEER_VALUE_RANK / PEER_VOL_RANK from real cross-sectional ranks
           within the batch. This fixes the train/serve skew where the model
           learned from real training ranks but inference received the neutral
           0.5 default.
        2. **Output rank normalisation (output side)** — when
           cross_sectional_rank=True, raw model probabilities are replaced by
           their uniform [0,1] rank across the universe before mapping to
           ml_score. This prevents the compressed-score problem where all
           stocks receive near-identical raw predictions in OOS regimes.

        Args:
            history_dict: {symbol: ohlcv_df}
            cross_sectional_rank: Apply output-side rank normalisation (default True).
            sector_map: optional {symbol: sector} for sector-grouped peer ranks.

        Returns:
            {symbol: MLScore}
        """
        # Batch-compute features so PEER_*_RANK gets real cross-sectional values
        # (compute_alpha_features_batch calls populate_peer_ranks when ≥3 syms).
        from ..data.alpha_features import compute_alpha_features_batch

        batch_feats = compute_alpha_features_batch(
            history_dict,
            min_bars=self.min_bars,
            sector_map=sector_map,
            populate_peer_ranks_flag=True,
        )

        results = {}
        for symbol, df in history_dict.items():
            if symbol in batch_feats.index:
                feat_row = batch_feats.loc[symbol]
                results[symbol] = self.predict(
                    symbol, df, precomputed_features=feat_row,
                )
            else:
                # Fall back to single-symbol path (will return NEUTRAL if no data)
                results[symbol] = self.predict(symbol, df)

        if not cross_sectional_rank or len(results) < 3:
            return results

        # Collect raw probability_up scores from models that actually ran
        scored = {sym: r for sym, r in results.items() if r.model_available and r.features_computed}
        if len(scored) < 3:
            return results

        import numpy as np
        from scipy.stats import rankdata

        syms = list(scored.keys())
        raw = np.array([scored[s].probability_up for s in syms])

        if raw.std() < 1e-8:
            return results  # all identical — ranking would be arbitrary

        ranks = rankdata(raw) / len(raw)  # uniform [0, 1]

        for sym, rank_score in zip(syms, ranks):
            orig = scored[sym]
            new_ml = round(rank_score * 100, 1)
            direction = "UP" if rank_score > 0.6 else ("DOWN" if rank_score < 0.4 else "NEUTRAL")
            results[sym] = MLScore(
                symbol=orig.symbol,
                ml_score=new_ml,
                predicted_direction=direction,
                probability_up=float(rank_score),
                features_computed=orig.features_computed,
                model_available=orig.model_available,
                model_version=orig.model_version,
            )

        return results
