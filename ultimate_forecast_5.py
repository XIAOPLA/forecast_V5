# -*- coding: utf-8 -*-
"""
智能物料需求预测系统 - 最优时间区间自适应版 (v5)
改进点：
1. 删除时间衰减加权分析
2. 为每种物料自动寻优最新区间（13-26周）作为训练集
3. 既能捕获最新特征，又尽量排除噪声

核心改进：
1. CUSUM变化点检测 - 识别均值结构性漂移
2. 近期窗口对比 - 检测模式漂移并自适应切换
3. OptimalIntervalFinder - 自动寻优最新时间区间

主要指标：MASE (Mean Absolute Scaled Error)
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)


class ChangePointDetector:
    """
    变化点检测器
    检测时间序列中的结构性变化（均值漂移、方差变化等）
    """

    @staticmethod
    def detect_cusum(series, threshold_sigma=1.5):
        """
        CUSUM检测 - 检测均值漂移

        原理：累积偏差超过阈值时，判定发生了结构性变化
        返回：(变化点索引, 显著性得分)
        """
        series = np.array(series, dtype=float)
        n = len(series)
        if n < 4:
            return None, 0.0

        mean_val = np.mean(series)
        std_val = np.std(series)
        if std_val < 1e-10:
            return None, 0.0

        standardized = (series - mean_val) / std_val

        cusum_pos = np.zeros(n)
        cusum_neg = np.zeros(n)

        for i in range(1, n):
            cusum_pos[i] = max(0, cusum_pos[i - 1] + standardized[i] - 0.5)
            cusum_neg[i] = min(0, cusum_neg[i - 1] + standardized[i] + 0.5)

        threshold = threshold_sigma

        change_idx = None
        for i in range(1, n):
            if cusum_pos[i] > threshold or cusum_neg[i] < -threshold:
                change_idx = i
                break

        significance = max(np.max(cusum_pos), -np.min(cusum_neg)) / threshold if threshold > 0 else 0

        return change_idx, significance

    @staticmethod
    def detect_mean_shift(series):
        """
        均值漂移检测 - Mann-Whitney U检验

        比较前半段和后半段的分布是否显著不同
        返回：(变化点索引, 显著性得分)
        """
        series = np.array(series, dtype=float)
        n = len(series)
        if n < 6:
            return None, 0.0

        half = n // 2
        first_half = series[:half]
        second_half = series[half:]

        try:
            stat, p_value = stats.mannwhitneyu(first_half, second_half, alternative='two-sided')
            if p_value < 0.15:
                return half, 1 - p_value
        except:
            pass

        return None, 0.0

    @staticmethod
    def detect_variance_shift(series):
        """
        方差变化检测 - 比较前半段和后半段的方差

        返回：(变化点索引, 显著性得分)
        """
        series = np.array(series, dtype=float)
        n = len(series)
        if n < 6:
            return None, 0.0

        half = n // 2
        first_half = series[:half]
        second_half = series[half:]

        var1 = np.var(first_half)
        var2 = np.var(second_half)

        if var1 < 1e-10 and var2 < 1e-10:
            return None, 0.0

        ratio = max(var1, var2) / (min(var1, var2) + 1e-10)
        if ratio > 3.0:
            return half, min(1.0, (ratio - 3.0) / 7.0)

        return None, 0.0

    @staticmethod
    def detect(series):
        """
        综合变化点检测

        运行多种检测方法，选择最显著的变化点
        要求变化点之后至少有3个观测值（确保有足够近期数据）
        """
        series = np.array(series, dtype=float)
        n = len(series)

        candidates = []

        cp1, sig1 = ChangePointDetector.detect_cusum(series)
        if cp1 is not None and cp1 < n - 2:
            candidates.append((cp1, sig1, 'cusum'))

        cp2, sig2 = ChangePointDetector.detect_mean_shift(series)
        if cp2 is not None and cp2 < n - 2:
            candidates.append((cp2, sig2, 'mean_shift'))

        cp3, sig3 = ChangePointDetector.detect_variance_shift(series)
        if cp3 is not None and cp3 < n - 2:
            candidates.append((cp3, sig3, 'variance_shift'))

        if not candidates:
            return None

        candidates.sort(key=lambda x: -x[1])
        return candidates[0][0]


class DataAnalyzer:
    """
    三层七模式数据分类器
    """

    THRESHOLD_SPARSE = 0.8
    THRESHOLD_INTERMITTENT = 0.25
    THRESHOLD_CV = 0.7
    TREND_PVALUE_THRESHOLD = 0.05
    TREND_R2_THRESHOLD = 0.1

    def __init__(self, series):
        self.series = np.array(series, dtype=float)
        self.non_zero = self.series[self.series > 0]
        self.analysis = self._analyze()

    def _analyze(self):
        s = self.series
        n = len(s)
        non_zero = self.non_zero

        zero_ratio = np.sum(s == 0) / n if n > 0 else 1.0
        cv = np.std(non_zero) / np.mean(non_zero) if len(non_zero) > 0 and np.mean(non_zero) > 0 else 0

        if len(non_zero) >= 3:
            try:
                skewness = stats.skew(non_zero)
                kurtosis = stats.kurtosis(non_zero)
            except:
                skewness = 0
                kurtosis = 0
        else:
            skewness = 0
            kurtosis = 0

        diff = np.diff(s)
        volatility = np.std(diff) / np.mean(np.abs(s)) if np.mean(np.abs(s)) > 0 else 0

        acf_values = [self._autocorr(s, lag) for lag in range(1, min(13, n))]

        trend_direction, trend_pvalue, trend_r2 = self._detect_trend(s)
        seasonal_flag, seasonal_period, seasonal_acf_threshold = self._detect_seasonality(s)

        recent_trend = self._recent_trend(s)
        stability = self._compute_stability(s)

        return {
            'zero_ratio': zero_ratio,
            'cv': cv,
            'skewness': skewness,
            'kurtosis': kurtosis,
            'volatility': volatility,
            'acf_1': acf_values[0] if len(acf_values) > 0 else 0,
            'acf_3': acf_values[2] if len(acf_values) > 2 else 0,
            'acf_5': acf_values[4] if len(acf_values) > 4 else 0,
            'acf_values': acf_values,
            'trend_direction': trend_direction,
            'trend_pvalue': trend_pvalue,
            'trend_r2': trend_r2,
            'seasonal_flag': seasonal_flag,
            'seasonal_period': seasonal_period,
            'seasonal_acf_threshold': seasonal_acf_threshold,
            'mean': np.mean(s),
            'std': np.std(s),
            'median': np.median(s),
            'non_zero_count': len(non_zero),
            'total_demand': np.sum(s),
            'recent_trend': recent_trend,
            'demand_size_variability': np.std(non_zero) if len(non_zero) > 1 else 0,
            'stability': stability,
            'quantile_25': np.percentile(s, 25),
            'quantile_75': np.percentile(s, 75),
        }

    def _autocorr(self, s, lag):
        if len(s) <= lag:
            return 0
        try:
            return np.corrcoef(s[:-lag], s[lag:])[0, 1]
        except:
            return 0

    def _detect_trend(self, s):
        if len(s) < 3:
            return 'none', 1.0, 0.0
        try:
            x = np.arange(len(s))
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, s)
            r2 = r_value ** 2

            is_significant = p_value < self.TREND_PVALUE_THRESHOLD and r2 > self.TREND_R2_THRESHOLD
            if is_significant:
                direction = 'increasing' if slope > 0 else 'decreasing'
            else:
                direction = 'none'

            return direction, p_value, r2
        except:
            return 'none', 1.0, 0.0

    def _detect_seasonality(self, s):
        if len(s) < 12:
            return False, 0, 0.0

        try:
            n = len(s)
            acf_threshold = 1.96 / np.sqrt(n)

            acf_lag12 = self._autocorr(s, 12)
            acf_lag4 = self._autocorr(s, 4) if n > 4 else 0
            acf_lag3 = self._autocorr(s, 3) if n > 3 else 0

            if acf_lag12 > acf_threshold:
                return True, 12, acf_threshold
            elif acf_lag4 > acf_threshold or acf_lag3 > acf_threshold:
                period = 4 if acf_lag4 >= acf_lag3 else 3
                return True, period, acf_threshold

            return False, 0, acf_threshold
        except:
            return False, 0, 0.0

    def _recent_trend(self, s):
        if len(s) < 10:
            return 0
        recent = s[-10:]
        x = np.arange(len(recent))
        try:
            slope, _, _, _, _ = stats.linregress(x, recent)
            return slope
        except:
            return 0

    def _compute_stability(self, s):
        if len(s) < 5:
            return 1.0
        recent = s[-5:]
        older = s[-10:-5] if len(s) >= 10 else s[:-5]
        if len(older) == 0:
            return 1.0
        return np.abs(np.mean(recent) - np.mean(older)) / (np.mean(np.abs(s)) + 1e-10)

    def get_pattern_type(self):
        a = self.analysis

        if np.sum(self.series) == 0:
            return 'all_zero'

        if a['seasonal_flag']:
            return 'seasonal'

        if a['trend_direction'] != 'none':
            return 'trending'

        if a['zero_ratio'] >= self.THRESHOLD_SPARSE:
            return 'sparse'

        is_high_intermittent = a['zero_ratio'] >= self.THRESHOLD_INTERMITTENT
        is_high_volatility = a['cv'] >= self.THRESHOLD_CV

        if is_high_intermittent and is_high_volatility:
            return 'lumpy'
        elif is_high_intermittent and not is_high_volatility:
            return 'intermittent'
        elif not is_high_intermittent and is_high_volatility:
            return 'erratic'
        else:
            return 'stable'


class OptimalIntervalFinder:
    """
    最优时间区间寻优器
    为每种物料自动找到最优的最新区间，既能捕获最新特征，又排除噪声
    """

    MIN_INTERVAL = 13
    MAX_INTERVAL = 26
    TEST_SIZE = 5

    def __init__(self, series):
        """
        series: 完整的历史需求序列
        """
        self.series = np.array(series, dtype=float)
        self.total_length = len(self.series)
        self.optimal_interval = None
        self.optimal_mase = float('inf')
        self.interval_scores = {}
        self._find_optimal_interval()

    def _find_optimal_interval(self):
        """
        遍历不同的区间长度（13-26周），选择MASE最小的区间
        策略：从靠近末尾的位置截取不同长度的序列作为训练数据
        """
        # 确保有足够的数据
        min_required = self.MIN_INTERVAL + self.TEST_SIZE
        if self.total_length < min_required:
            # 如果数据不足，使用全部数据
            self.optimal_interval = max(self.MIN_INTERVAL, self.total_length - self.TEST_SIZE)
            return

        # 遍历可能的区间长度
        for interval_len in range(self.MIN_INTERVAL, self.MAX_INTERVAL + 1):
            # 从末尾往前数interval_len周，再向前TEST_SIZE周用于测试
            # 选取最新的interval_len + TEST_SIZE周数据
            if interval_len + self.TEST_SIZE > self.total_length:
                continue

            # 截取区间数据
            end_idx = self.total_length - self.TEST_SIZE
            start_idx = max(0, end_idx - interval_len)

            train_data = self.series[max(0, end_idx - interval_len):end_idx]
            test_data = self.series[end_idx:self.total_length]

            # 如果训练数据长度不足，跳过
            if len(train_data) < self.MIN_INTERVAL:
                continue

            # 评估MASE
            mase = self._evaluate_interval(train_data, test_data)
            self.interval_scores[interval_len] = mase

            # 记录最优区间
            if mase < self.optimal_mase:
                self.optimal_mase = mase
                self.optimal_interval = interval_len

        # 如果没有找到有效的区间，使用默认值
        if self.optimal_interval is None:
            self.optimal_interval = self.MIN_INTERVAL

    def _evaluate_interval(self, train, test):
        """
        评估给定区间的MASE值
        使用简单的移动平均预测来快速评估
        """
        train = np.array(train, dtype=float)
        test = np.array(test, dtype=float)

        if len(train) < 3:
            return float('inf')

        # 使用简单的5周移动平均预测
        if len(train) >= 5:
            forecast = np.mean(train[-5:]) * len(test)
        else:
            forecast = np.mean(train) * len(test)

        actual = np.sum(test)
        mae = abs(forecast - actual) / len(test) if len(test) > 0 else 0

        # 计算MASE
        naive_errors = np.abs(np.diff(train))
        if len(naive_errors) > 0 and np.mean(naive_errors) > 1e-10:
            mase = mae / np.mean(naive_errors)
        else:
            mase = mae if mae > 0 else 0.0

        return mase

    def get_optimal_data(self):
        """
        返回最优区间对应的训练数据
        """
        if self.optimal_interval is None:
            self.optimal_interval = self.MIN_INTERVAL

        # 从末尾往前取optimal_interval周
        start_idx = max(0, self.total_length - self.TEST_SIZE - self.optimal_interval)
        end_idx = self.total_length - self.TEST_SIZE

        return self.series[start_idx:end_idx], self.optimal_interval


class AdaptiveDataAnalyzer:
    """
    自适应数据分类器 - 使用最优时间区间

    改进：删除时间衰减加权分析，改用最优时间区间寻优

    决策逻辑：
    - 根据最优时间区间的最新特征分析数据
    - 对比全历史和近期模式，检测漂移
    - 采用最适合当前数据的模式
    """

    THRESHOLD_SPARSE = 0.8
    THRESHOLD_INTERMITTENT = 0.25
    THRESHOLD_CV = 0.7
    TREND_R2_THRESHOLD = 0.1

    def __init__(self, series):
        self.series = np.array(series, dtype=float)
        self.n = len(self.series)

        # 全历史分析
        self.full_analyzer = DataAnalyzer(self.series)
        self.full_pattern = self.full_analyzer.get_pattern_type()
        self.full_analysis = self.full_analyzer.analysis

        # 最优区间寻优
        interval_finder = OptimalIntervalFinder(self.series)
        self.optimal_interval = interval_finder.optimal_interval
        self.optimal_interval_mase = interval_finder.optimal_mase
        optimal_data, _ = interval_finder.get_optimal_data()

        # 最优区间分析
        self.optimal_analyzer = DataAnalyzer(optimal_data)
        self.optimal_pattern = self.optimal_analyzer.get_pattern_type()
        self.optimal_analysis = self.optimal_analyzer.analysis

        # 近期窗口分析（用于对比）
        recent_len = max(4, self.n // 2)
        self.recent_series = self.series[-recent_len:]
        self.recent_analyzer = DataAnalyzer(self.recent_series)
        self.recent_pattern = self.recent_analyzer.get_pattern_type()
        self.recent_analysis = self.recent_analyzer.analysis

        # 检测变化点
        self.change_point = ChangePointDetector.detect(self.series)

        if self.change_point is not None and self.change_point < self.n - 2:
            self.post_change_series = self.series[self.change_point:]
            self.post_change_analyzer = DataAnalyzer(self.post_change_series)
            self.post_change_pattern = self.post_change_analyzer.get_pattern_type()
            self.post_change_analysis = self.post_change_analyzer.analysis
        else:
            self.post_change_series = None
            self.post_change_pattern = None
            self.post_change_analysis = None

        # 最终模式决策
        self.analysis, self.pattern = self._resolve_pattern()

        self.pattern_shift_detected = (self.full_pattern != self.optimal_pattern)
        self.drift_info = self._compute_drift_info()

    def _resolve_pattern(self):
        """
        模式决策逻辑：优先采用最优区间的模式
        如果最优区间模式与全历史不同，说明有概念漂移，采用最新模式
        """
        # 优先采用最优区间的模式（代表最新特征）
        if self.optimal_pattern != self.full_pattern:
            return self.optimal_analysis, self.optimal_pattern

        # 如果最优区间与全历史一致，检查是否有变化点
        if (self.post_change_pattern is not None
                and self.post_change_pattern == self.optimal_pattern
                and self.optimal_pattern != self.full_pattern):
            return self.optimal_analysis, self.optimal_pattern

        # 否则采用最优区间的模式
        return self.optimal_analysis, self.optimal_pattern

    def _compute_drift_info(self):
        return {
            'full_pattern': self.full_pattern,
            'optimal_pattern': self.optimal_pattern,
            'recent_pattern': self.recent_pattern,
            'post_change_pattern': self.post_change_pattern,
            'optimal_interval': self.optimal_interval,
            'optimal_interval_mase': self.optimal_interval_mase,
            'change_point': self.change_point,
            'pattern_shift': self.pattern_shift_detected,
            'full_zero_ratio': self.full_analysis['zero_ratio'],
            'optimal_zero_ratio': self.optimal_analysis['zero_ratio'],
            'recent_zero_ratio': self.recent_analysis['zero_ratio'],
            'full_cv': self.full_analysis['cv'],
            'optimal_cv': self.optimal_analysis['cv'],
            'recent_cv': self.recent_analysis['cv'],
            'full_trend': self.full_analysis['trend_direction'],
            'optimal_trend': self.optimal_analysis['trend_direction'],
            'recent_trend': self.recent_analysis['trend_direction'],
        }


class UltimateForecastMethods:
    """
    深度优化版预测方法类
    所有方法都支持horizon参数，一次性预测N期总需求
    """

    @staticmethod
    def moving_average(series, horizon=5, window=5):
        series = np.array(series, dtype=float)
        if len(series) < window:
            avg = np.mean(series)
        else:
            avg = np.mean(series[-window:])

        return avg * horizon

    @staticmethod
    def optimized_ses(series, horizon=5):
        series = np.array(series, dtype=float)
        if len(series) < 3:
            return np.mean(series) * horizon

        def objective(alpha):
            if alpha <= 0.01 or alpha >= 0.99:
                return 1e10
            result = series[0]
            sse = 0
            for val in series[1:]:
                error = val - result
                sse += error ** 2
                result = alpha * val + (1 - alpha) * result
            return sse

        try:
            result = minimize(objective, x0=[0.3], bounds=[(0.01, 0.99)], method='L-BFGS-B')
            best_alpha = result.x[0]
        except:
            best_alpha = 0.3

        result = series[0]
        for val in series[1:]:
            result = best_alpha * val + (1 - best_alpha) * result

        return result * horizon

    @staticmethod
    def optimized_des(series, horizon=5):
        series = np.array(series, dtype=float)
        if len(series) < 4:
            return UltimateForecastMethods.optimized_ses(series, horizon)

        def objective(params):
            alpha, beta = params
            if alpha <= 0.01 or alpha >= 0.99 or beta <= 0 or beta >= 0.5:
                return 1e10

            level = series[0]
            trend = series[1] - series[0]
            sse = 0

            for i in range(1, len(series)):
                error = series[i] - (level + trend)
                sse += error ** 2
                new_level = alpha * series[i] + (1 - alpha) * (level + trend)
                trend = beta * (new_level - level) + (1 - beta) * trend
                level = new_level

            return sse

        try:
            result = minimize(objective, x0=[0.3, 0.1], bounds=[(0.01, 0.99), (0.001, 0.3)], method='L-BFGS-B')
            best_alpha, best_beta = result.x
        except:
            best_alpha, best_beta = 0.3, 0.1

        level = series[0]
        trend = series[1] - series[0]

        for i in range(1, len(series)):
            new_level = best_alpha * series[i] + (1 - best_alpha) * (level + trend)
            trend = best_beta * (new_level - level) + (1 - best_beta) * trend
            level = new_level

        total_forecast = 0
        for h in range(1, horizon + 1):
            total_forecast += max(0, level + h * trend)

        return total_forecast

    @staticmethod
    def holt_winters(series, horizon=5, alpha=0.3, beta=0.1, gamma=0.1, season_length=12):
        series = np.array(series, dtype=float)
        n = len(series)

        if n < season_length * 2:
            return UltimateForecastMethods.optimized_des(series, horizon)

        level = np.mean(series[:season_length])
        trend = (np.mean(series[season_length:2 * season_length]) - level) / season_length
        seasonal = np.zeros(season_length)
        for i in range(season_length):
            seasonal[i] = series[i] - level

        for i in range(season_length, n):
            new_level = alpha * (series[i] - seasonal[i % season_length]) + (1 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1 - beta) * trend
            seasonal[i % season_length] = gamma * (series[i] - new_level) + (1 - gamma) * seasonal[i % season_length]
            level = new_level

        total_forecast = 0
        for h in range(1, horizon + 1):
            forecast = level + h * trend + seasonal[(n + h) % season_length]
            total_forecast += max(0, forecast)

        return total_forecast

    @staticmethod
    def seasonal_naive(series, horizon=5, season_length=12):
        series = np.array(series, dtype=float)
        if len(series) < season_length:
            return series[-1] * horizon if len(series) > 0 else 0

        total_forecast = 0
        for h in range(1, horizon + 1):
            idx = len(series) - season_length + (h - 1) % season_length
            if idx >= 0:
                total_forecast += series[idx]

        return total_forecast

    @staticmethod
    def sba(series, horizon=5, alpha=0.1):
        series = np.array(series, dtype=float)
        if len(series) == 0:
            return 0

        non_zero_indices = np.where(series > 0)[0]
        if len(non_zero_indices) == 0:
            return 0

        non_zero_values = series[non_zero_indices]

        if len(non_zero_indices) > 1:
            intervals = np.diff(non_zero_indices)
            mean_interval = np.mean(intervals)
        else:
            mean_interval = len(series)

        level = non_zero_values[0]
        for i in range(1, len(non_zero_values)):
            level = alpha * non_zero_values[i] + (1 - alpha) * level

        if mean_interval > 0:
            expected_demands = horizon / mean_interval
        else:
            expected_demands = horizon

        correction_factor = (1 - alpha / 2)

        total_demand = expected_demands * level * correction_factor

        return max(0, total_demand)

    @staticmethod
    def tsb_opt(series, horizon=5):
        series = np.array(series, dtype=float)
        n = len(series)
        if n == 0:
            return 0

        def objective(params):
            alpha, beta = params
            if alpha <= 0.01 or alpha >= 0.99 or beta <= 0.01 or beta >= 0.99:
                return 1e10

            p = 1.0 if series[0] > 0 else 0.0
            d = series[0] if series[0] > 0 else 0.0
            sse = 0

            for i in range(1, n):
                forecast = p * d
                sse += (series[i] - forecast) ** 2
                if series[i] > 0:
                    p = p + alpha * (1 - p)
                    d = d + beta * (series[i] - d)
                else:
                    p = p - alpha * p

            return sse

        try:
            result = minimize(objective, x0=[0.1, 0.1], bounds=[(0.01, 0.5), (0.01, 0.5)], method='L-BFGS-B')
            best_alpha, best_beta = result.x
        except:
            best_alpha, best_beta = 0.1, 0.1

        p = 1.0 if series[0] > 0 else 0.0
        d = series[0] if series[0] > 0 else 0.0

        for i in range(1, n):
            if series[i] > 0:
                p = p + best_alpha * (1 - p)
                d = d + best_beta * (series[i] - d)
            else:
                p = p - best_alpha * p

        total_demand = p * d * horizon

        return max(0, total_demand)

    @staticmethod
    def median_forecast(series, horizon=5, window=5):
        series = np.array(series, dtype=float)
        if len(series) < window:
            median_val = np.median(series)
        else:
            median_val = np.median(series[-window:])

        return median_val * horizon

    @staticmethod
    def interval_based_forecast(series, horizon=5):
        series = np.array(series, dtype=float)
        if len(series) == 0:
            return 0

        non_zero_indices = np.where(series > 0)[0]
        if len(non_zero_indices) == 0:
            return 0

        non_zero_values = series[non_zero_indices]

        if len(non_zero_indices) > 1:
            intervals = np.diff(non_zero_indices)
            mean_interval = np.mean(intervals)
        else:
            mean_interval = len(series)

        mean_demand = np.mean(non_zero_values[-5:]) if len(non_zero_values) >= 5 else np.mean(non_zero_values)

        last_demand_idx = non_zero_indices[-1]
        periods_since_last = len(series) - last_demand_idx - 1

        if mean_interval > 0:
            expected_demands = horizon / mean_interval

            if periods_since_last >= mean_interval:
                expected_demands += 0.5
            elif periods_since_last > 0:
                adjustment = (periods_since_last / mean_interval) * 0.3
                expected_demands += adjustment
        else:
            expected_demands = horizon

        total_demand = expected_demands * mean_demand

        return max(0, total_demand)


class AdaptiveModelSelector:
    """
    自适应模型选择器
    基于MASE选择最优方法，使用自适应分类器识别当前模式
    """

    @staticmethod
    def select_best_method(series, test_size=5):
        series = np.array(series, dtype=float)

        if np.sum(series) == 0:
            return 'zero', {'method': 'zero', 'mase': 0, 'total_error': 0, 'pattern': 'all_zero',
                            'drift_info': None}, {}

        if len(series) <= test_size:
            return 'moving_average', {'method': 'moving_average', 'mase': 0, 'total_error': 0,
                                      'pattern': 'unknown', 'drift_info': None}, {}

        train = series[:-test_size]
        test = series[-test_size:]
        actual_total = np.sum(test)

        adaptive_analyzer = AdaptiveDataAnalyzer(train)
        pattern = adaptive_analyzer.pattern
        analysis = adaptive_analyzer.analysis
        drift_info = adaptive_analyzer.drift_info

        methods_results = {}

        if pattern in ['seasonal', 'trending']:
            methods_to_test = {
                'holt_winters': lambda s: UltimateForecastMethods.holt_winters(s, horizon=test_size),
                'optimized_des': lambda s: UltimateForecastMethods.optimized_des(s, horizon=test_size),
                'seasonal_naive': lambda s: UltimateForecastMethods.seasonal_naive(s, horizon=test_size),
            }
        elif pattern == 'sparse':
            methods_to_test = {
                'interval_based': lambda s: UltimateForecastMethods.interval_based_forecast(s, horizon=test_size),
                'median_5': lambda s: UltimateForecastMethods.median_forecast(s, horizon=test_size, window=5),
            }
        elif pattern == 'stable':
            methods_to_test = {
                'optimized_ses': lambda s: UltimateForecastMethods.optimized_ses(s, horizon=test_size),
                'ma_3': lambda s: UltimateForecastMethods.moving_average(s, horizon=test_size, window=3),
                'ma_5': lambda s: UltimateForecastMethods.moving_average(s, horizon=test_size, window=5),
                'ma_7': lambda s: UltimateForecastMethods.moving_average(s, horizon=test_size, window=7),
                'interval_based': lambda s: UltimateForecastMethods.interval_based_forecast(s, horizon=test_size),
            }
        else:
            methods_to_test = {
                'sba': lambda s: UltimateForecastMethods.sba(s, horizon=test_size),
                'tsb_opt': lambda s: UltimateForecastMethods.tsb_opt(s, horizon=test_size),
                'median_5': lambda s: UltimateForecastMethods.median_forecast(s, horizon=test_size, window=5),
                'ma_5': lambda s: UltimateForecastMethods.moving_average(s, horizon=test_size, window=5),
                'interval_based': lambda s: UltimateForecastMethods.interval_based_forecast(s, horizon=test_size),
            }

        for method_name, forecast_func in methods_to_test.items():
            try:
                forecast_total = forecast_func(train)
                mase, total_error = AdaptiveModelSelector._calculate_metrics(forecast_total, actual_total, train)
                methods_results[method_name] = {
                    'mase': mase,
                    'total_error': total_error,
                    'forecast_total': forecast_total
                }
            except Exception as e:
                methods_results[method_name] = {
                    'mase': 1e10,
                    'total_error': abs(actual_total),
                    'forecast_total': 0
                }

        valid_results = {k: v for k, v in methods_results.items() if v['mase'] < 1e10}

        if valid_results:
            best_method = min(valid_results.items(), key=lambda x: x[1]['mase'])
        else:
            best_method = min(methods_results.items(), key=lambda x: x[1]['mase'])

        return best_method[0], {
            'method': best_method[0],
            'mase': best_method[1]['mase'],
            'total_error': best_method[1]['total_error'],
            'forecast_total': best_method[1]['forecast_total'],
            'actual_total': actual_total,
            'pattern': pattern,
            'analysis': analysis,
            'drift_info': drift_info
        }, methods_results

    @staticmethod
    def _calculate_metrics(forecast_total, actual_total, train=None):
        total_error = abs(forecast_total - actual_total)

        mase = 0.0
        if train is not None and len(train) > 1:
            horizon = 5
            avg_forecast = forecast_total / horizon
            avg_actual = actual_total / horizon

            mae = abs(avg_forecast - avg_actual)

            naive_errors = np.abs(np.diff(train))

            if len(naive_errors) > 0 and np.mean(naive_errors) > 1e-10:
                mase = mae / np.mean(naive_errors)
            else:
                mase = mae if mae > 0 else 0.0

        return mase, total_error


class AdaptiveForecaster:

    def __init__(self, data_path, test_periods=5):
        self.data = pd.read_csv(data_path)
        self.test_periods = test_periods
        self.materials = self.data.iloc[:, 0].values
        self.time_series = self.data.iloc[:, 1:].values
        self.results = {}
        self.summary = {}
        self.drift_analysis = {}

    def run_analysis(self):
        print("=" * 80)
        print("智能物料需求预测系统 - 最优时间区间自适应版 (v5)")
        print("改进：删除时间衰减加权 + 自动寻优最新区间（13-26周）")
        print("=" * 80)
        print(f"\n数据概览:")
        print(f"  - 物料数量: {len(self.materials)}")
        print(f"  - 历史周期数: {self.time_series.shape[1]}")
        print(f"  - 测试集周期数: {self.test_periods}")
        print(f"  - 训练集周期数: {self.time_series.shape[1] - self.test_periods}")
        print(f"  - 预测方式: 一次性预测{self.test_periods}期总需求")
        print(f"  - 最优区间范围: {OptimalIntervalFinder.MIN_INTERVAL}-{OptimalIntervalFinder.MAX_INTERVAL}周")

        print("\n正在分析各物料数据特点并自动寻优最新区间...")
        print("主要评估指标: MASE (Mean Absolute Scaled Error)")
        print("分类策略: 自适应模式分类（变化点检测 + 最优区间寻优）")

        for idx, material in enumerate(self.materials):
            if (idx + 1) % 100 == 0:
                print(f"  已处理: {idx + 1}/{len(self.materials)} 个物料")

            series = self.time_series[idx]

            if np.sum(series) == 0:
                self.results[material] = {
                    'best_method': 'zero',
                    'forecast_total': 0,
                    'actual_total': 0,
                    'mase': 0,
                    'total_error': 0,
                    'pattern': 'all_zero',
                    'optimal_interval': 0,
                    'drift_info': None,
                    'all_methods_results': {}
                }
                continue

            best_method_name, method_info, all_results = AdaptiveModelSelector.select_best_method(
                series, self.test_periods)

            self.results[material] = {
                'best_method': best_method_name,
                'forecast_total': method_info['forecast_total'],
                'actual_total': method_info['actual_total'],
                'mase': method_info['mase'],
                'total_error': method_info['total_error'],
                'pattern': method_info['pattern'],
                'analysis': method_info['analysis'],
                'optimal_interval': method_info['drift_info']['optimal_interval'] if method_info['drift_info'] else 0,
                'drift_info': method_info['drift_info'],
                'all_methods_results': all_results
            }

        print(f"  已处理: {len(self.materials)}/{len(self.materials)} 个物料")
        self._generate_summary()
        self._analyze_drift()

    def _generate_summary(self):
        method_counts = {}
        pattern_counts = {}
        total_mase = []
        total_error_list = []
        total_intervals = []

        baseline_mase = []
        baseline_total_error = []

        for material, result in self.results.items():
            method = result['best_method']
            pattern = result['pattern']

            method_counts[method] = method_counts.get(method, 0) + 1
            pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1

            if result['mase'] is not None and not np.isinf(result['mase']):
                total_mase.append(result['mase'])
                total_error_list.append(result['total_error'])

            if result['optimal_interval'] > 0:
                total_intervals.append(result['optimal_interval'])

            series = self.time_series[list(self.materials).index(material)]
            train = series[:-self.test_periods]
            test = series[-self.test_periods:]
            actual_total = np.sum(test)

            if len(train) >= 5:
                baseline_forecast = np.mean(train[-5:]) * self.test_periods
            else:
                baseline_forecast = np.mean(train) * self.test_periods

            baseline_error_val = abs(baseline_forecast - actual_total)

            baseline_mae = abs(baseline_forecast / self.test_periods - actual_total / self.test_periods)
            naive_errors = np.abs(np.diff(train))
            if len(naive_errors) > 0 and np.mean(naive_errors) > 1e-10:
                baseline_mase_val = baseline_mae / np.mean(naive_errors)
            else:
                baseline_mase_val = baseline_mae if baseline_mae > 0 else 0.0

            baseline_mase.append(baseline_mase_val)
            baseline_total_error.append(baseline_error_val)

        self.summary = {
            'method_distribution': method_counts,
            'pattern_distribution': pattern_counts,
            'avg_mase': np.mean(total_mase) if total_mase else 0,
            'avg_total_error': np.mean(total_error_list) if total_error_list else 0,
            'avg_optimal_interval': np.mean(total_intervals) if total_intervals else 0,
            'baseline_avg_mase': np.mean(baseline_mase) if baseline_mase else 0,
            'baseline_avg_total_error': np.mean(baseline_total_error) if baseline_total_error else 0,
            'improvement_mase': (np.mean(baseline_mase) - np.mean(total_mase)) / np.mean(baseline_mase) * 100 if np.mean(baseline_mase) > 0 else 0,
            'improvement_total_error': (np.mean(baseline_total_error) - np.mean(total_error_list)) / np.mean(baseline_total_error) * 100 if np.mean(baseline_total_error) > 0 else 0,
        }

    def _analyze_drift(self):
        drift_count = 0
        change_point_count = 0
        pattern_transitions = defaultdict(int)
        drift_examples = []

        for material, result in self.results.items():
            drift_info = result.get('drift_info')
            if drift_info is None:
                continue

            if drift_info['pattern_shift']:
                drift_count += 1
                transition = f"{drift_info['full_pattern']}→{drift_info['optimal_pattern']}"
                pattern_transitions[transition] += 1

                if len(drift_examples) < 20:
                    drift_examples.append({
                        'material': material,
                        'full_pattern': drift_info['full_pattern'],
                        'optimal_pattern': drift_info['optimal_pattern'],
                        'recent_pattern': drift_info['recent_pattern'],
                        'change_point': drift_info['change_point'],
                        'optimal_interval': drift_info['optimal_interval'],
                        'full_zero_ratio': drift_info['full_zero_ratio'],
                        'optimal_zero_ratio': drift_info['optimal_zero_ratio'],
                        'full_cv': drift_info['full_cv'],
                        'optimal_cv': drift_info['optimal_cv'],
                        'final_pattern': result['pattern'],
                    })

            if drift_info['change_point'] is not None:
                change_point_count += 1

        self.drift_analysis = {
            'total_materials': len(self.materials),
            'drift_count': drift_count,
            'drift_ratio': drift_count / len(self.materials) * 100 if len(self.materials) > 0 else 0,
            'change_point_count': change_point_count,
            'change_point_ratio': change_point_count / len(self.materials) * 100 if len(self.materials) > 0 else 0,
            'pattern_transitions': dict(pattern_transitions),
            'drift_examples': drift_examples,
        }

    def print_summary(self):
        print("\n" + "=" * 80)
        print("预测结果汇总 (最优时间区间自适应版 - v5)")
        print("=" * 80)

        print("\n【三层七模式分布（自适应分类）】")
        print("  第一层 - 宏观结构特征:")
        for pattern in ['seasonal', 'trending']:
            count = self.summary['pattern_distribution'].get(pattern, 0)
            pct = count / len(self.materials) * 100
            print(f"    {pattern:15s}: {count:4d} 个物料 ({pct:5.1f}%)")

        print("\n  第二层 - 极端长尾特征:")
        count = self.summary['pattern_distribution'].get('sparse', 0)
        pct = count / len(self.materials) * 100
        print(f"    {'sparse':15s}: {count:4d} 个物料 ({pct:5.1f}%)")

        print("\n  第三层 - SBC矩阵四象限:")
        for pattern in ['lumpy', 'intermittent', 'erratic', 'stable']:
            count = self.summary['pattern_distribution'].get(pattern, 0)
            pct = count / len(self.materials) * 100
            print(f"    {pattern:15s}: {count:4d} 个物料 ({pct:5.1f}%)")

        print("\n【最优预测方法分布】")
        sorted_methods = sorted(self.summary['method_distribution'].items(), key=lambda x: -x[1])
        for method, count in sorted_methods:
            pct = count / len(self.materials) * 100
            print(f"  {method:25s}: {count:4d} 个物料 ({pct:5.1f}%)")

        print("\n【最优时间区间分析】")
        print(f"  平均最优区间长度: {self.summary['avg_optimal_interval']:.1f} 周")
        print(f"  >>>>>>>>>> 区间范围: {OptimalIntervalFinder.MIN_INTERVAL}-{OptimalIntervalFinder.MAX_INTERVAL} 周")

        print("\n【预测性能对比】")
        print(f"  基准方法 (五期移动平均):")
        print(f"    - 平均MASE: {self.summary['baseline_avg_mase']:.4f}")
        print(f"    - 平均总量误差: {self.summary['baseline_avg_total_error']:.4f}")
        print(f"\n  自适应分类方法:")
        print(f"    - 平均MASE: {self.summary['avg_mase']:.4f}")
        print(f"    - 平均总量误差: {self.summary['avg_total_error']:.4f}")

        print(f"\n【性能提升】")
        print(f"  MASE提升: {self.summary['improvement_mase']:.2f}%")
        print(f"  总量误差提升: {self.summary['improvement_total_error']:.2f}%")

        self._print_drift_analysis()

    def _print_drift_analysis(self):
        da = self.drift_analysis

        print("\n" + "=" * 80)
        print("概念漂移分析报告")
        print("=" * 80)

        print(f"\n【漂移检测概览】")
        print(f"  总物料数: {da['total_materials']}")
        print(f"  检测到模式漂移的物料: {da['drift_count']} ({da['drift_ratio']:.1f}%)")
        print(f"  检测到变化点的物料: {da['change_point_count']} ({da['change_point_ratio']:.1f}%)")

        if da['pattern_transitions']:
            print(f"\n【模式转换类型分布】")
            sorted_transitions = sorted(da['pattern_transitions'].items(), key=lambda x: -x[1])
            for transition, count in sorted_transitions:
                pct = count / da['drift_count'] * 100 if da['drift_count'] > 0 else 0
                print(f"  {transition:30s}: {count:4d} 个物料 ({pct:5.1f}%)")

        if da['drift_examples']:
            print(f"\n【模式漂移示例（前10个）】")
            print(f"  {'通用码':<12s} {'全历史':>10s} {'最优':>10s} {'近期':>10s} {'最终':>10s} {'区间':>6s} {'变化点':>6s} {'零值比变化':>12s}")
            print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*6} {'-'*6} {'-'*12}")
            for ex in da['drift_examples'][:10]:
                zr_change = f"{ex['full_zero_ratio']:.2f}→{ex['optimal_zero_ratio']:.2f}"
                cp_str = str(ex['change_point']) if ex['change_point'] is not None else '-'
                mat_str = str(ex['material'])[:12]
                print(f"  {mat_str:<12s} {ex['full_pattern']:>10s} {ex['optimal_pattern']:>10s} "
                      f"{ex['recent_pattern']:>10s} {ex['final_pattern']:>10s} {ex['optimal_interval']:>6d} {cp_str:>6s} "
                      f"{zr_change:>12s}")

    def save_results(self, output_path):
        rows = []
        for material in self.materials:
            result = self.results[material]
            drift_info = result.get('drift_info', {})

            row = {
                '通用码': material,
                '数据模式(自适应)': result['pattern'],
                '数据模式(全历史)': drift_info.get('full_pattern', result['pattern']) if drift_info else result['pattern'],
                '数据模式(最优区间)': drift_info.get('optimal_pattern', result['pattern']) if drift_info else result['pattern'],
                '模式漂移': '是' if (drift_info and drift_info.get('pattern_shift', False)) else '否',
                '最优区间(周)': drift_info.get('optimal_interval', 0) if drift_info else 0,
                '变化点': drift_info.get('change_point', '') if drift_info else '',
                '最优方法': result['best_method'],
                '预测总量': round(result['forecast_total'], 2),
                '实际总量': round(result['actual_total'], 2),
                'MASE': round(result['mase'], 4),
                '绝对总量误差': round(result['total_error'], 2),
                '零值比例(全历史)': round(drift_info.get('full_zero_ratio', result['analysis']['zero_ratio']), 4) if drift_info else round(result['analysis']['zero_ratio'], 4),
                '零值比例(最优)': round(drift_info.get('optimal_zero_ratio', result['analysis']['zero_ratio']), 4) if drift_info else round(result['analysis']['zero_ratio'], 4),
                '变异系数(全历史)': round(drift_info.get('full_cv', result['analysis']['cv']), 4) if drift_info else round(result['analysis']['cv'], 4),
                '变异系数(最优)': round(drift_info.get('optimal_cv', result['analysis']['cv']), 4) if drift_info else round(result['analysis']['cv'], 4),
            }
            rows.append(row)

        df_results = pd.DataFrame(rows)
        df_results.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n预测结果已保存至: {output_path}")

    def save_comparison_report(self, output_path):
        comparison_rows = []

        for material in self.materials:
            series = self.time_series[list(self.materials).index(material)]
            train = series[:-self.test_periods]
            test = series[-self.test_periods:]
            actual_total = np.sum(test)

            result = self.results[material]

            if len(train) >= 5:
                baseline_forecast = np.mean(train[-5:]) * self.test_periods
            else:
                baseline_forecast = np.mean(train) * self.test_periods

            baseline_error = abs(baseline_forecast - actual_total)

            baseline_mae = abs(baseline_forecast / self.test_periods - actual_total / self.test_periods)
            naive_errors = np.abs(np.diff(train))
            if len(naive_errors) > 0 and np.mean(naive_errors) > 1e-10:
                baseline_mase = baseline_mae / np.mean(naive_errors)
            else:
                baseline_mase = baseline_mae if baseline_mae > 0 else 0.0

            smart_mase = result['mase']
            smart_error = result['total_error']

            mase_improve = (baseline_mase - smart_mase) / baseline_mase * 100 if baseline_mase > 0 else 0
            error_improve = (baseline_error - smart_error) / baseline_error * 100 if baseline_error > 0 else 0

            comparison_rows.append({
                '通用码': material,
                '数据模式': result['pattern'],
                '最优方法': result['best_method'],
                '最优区间(周)': result['optimal_interval'],
                '移动平均MASE': round(baseline_mase, 4),
                '智能方法MASE': round(smart_mase, 4),
                'MASE提升(%)': round(mase_improve, 2),
                '移动平均总量误差': round(baseline_error, 2),
                '智能方法总量误差': round(smart_error, 2),
                '总量误差提升(%)': round(error_improve, 2),
            })

        df_comparison = pd.DataFrame(comparison_rows)
        df_comparison.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"对比报告已保存至: {output_path}")

    def save_drift_report(self, output_path):
        da = self.drift_analysis

        rows = []
        for material in self.materials:
            result = self.results[material]
            drift_info = result.get('drift_info')
            if drift_info is None:
                continue

            rows.append({
                '通用码': material,
                '全历史模式': drift_info['full_pattern'],
                '最优区间模式': drift_info['optimal_pattern'],
                '近期模式': drift_info['recent_pattern'],
                '变化点后模式': drift_info.get('post_change_pattern', ''),
                '最终采用模式': result['pattern'],
                '模式漂移': '是' if drift_info['pattern_shift'] else '否',
                '最优区间长度': drift_info['optimal_interval'],
                '变化点位置': drift_info['change_point'] if drift_info['change_point'] is not None else '',
                '零值比(全历史)': round(drift_info['full_zero_ratio'], 4),
                '零值比(最优区间)': round(drift_info['optimal_zero_ratio'], 4),
                'CV(全历史)': round(drift_info['full_cv'], 4),
                'CV(最优区间)': round(drift_info['optimal_cv'], 4),
                '趋势(全历史)': drift_info['full_trend'],
                '趋势(最优区间)': drift_info['optimal_trend'],
                'MASE': round(result['mase'], 4),
                '最优方法': result['best_method'],
            })

        df_drift = pd.DataFrame(rows)
        df_drift.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"漂移分析报告已保存至: {output_path}")


def main():
    forecaster = AdaptiveForecaster('ready_data.csv', test_periods=5)
    forecaster.run_analysis()
    forecaster.print_summary()
    forecaster.save_results('ultimate_prediction_results_v5.csv')
    forecaster.save_comparison_report('comparison_report_v5.csv')
    forecaster.save_drift_report('drift_analysis_report_v5.csv')

    print("\n" + "=" * 80)
    print("预测完成!")
    print("=" * 80)


if __name__ == '__main__':
    main()
